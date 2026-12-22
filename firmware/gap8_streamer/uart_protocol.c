/*
 * uart_protocol.c — Local hardened overlay of vendor/nanocockpit/src/gap/lib/uart_protocol.c
 *
 * Fixes:
 *   1. Recognizes "!SRV" (12-byte srv_msg_t) for laptop NPU -> Crazyradio -> STM32 -> GAP8 return.
 *   2. Eliminates out-of-bounds write past protocol->buffer[128] during resync by validating
 *      CRC32 in-place (memcpy to stack uint32_t) and copying into aligned protocol->rx_message.
 *   3. Compacts buffer and preserves trailing bytes via memmove so back-to-back messages never drop.
 */

#include "uart_protocol.h"

#include "config.h"
#include "crc32.h"
#include "debug.h"
#include "time.h"
#include "trace.h"
#include "uart.h"

#include <pmsis.h>

#include <stdbool.h>
#include <string.h>

CO_FN_BEGIN(uart_protocol_task, uart_protocol_t *, protocol)
{
    static uint8_t *buffer;
    static uint8_t *raw;
    static uint32_t available_length;
    static uint32_t discarded_length;
    static uint32_t message_length;
    static uint32_t total_length;
    static uint32_t expected_crc;
    static uint32_t checksum;
    static uint32_t read_req;
    static uint32_t remaining_tail;

    buffer = protocol->buffer;
    available_length = 0;

    trace_set(TRACE_UART_PROTO_RESYNC, false);

    while (true) {
        discarded_length = 0;
        message_length = 0;

        if (available_length < UART_READ_SIZE) {
            read_req = UART_READ_SIZE - available_length;
            trace_set(TRACE_UART_PROTO_READ, true);
            available_length += uart_read_async(
                protocol->uart,
                buffer + available_length,
                read_req,
                co_event_init(&protocol->done_event)
            );
            CO_WAIT(&protocol->done_event);
            trace_set(TRACE_UART_PROTO_READ, false);
        }

        do {
            raw = buffer + discarded_length;

            if (memcmp(raw, UART_STATE_MSG_HEADER, UART_HEADER_LENGTH) == 0) {
                message_length = sizeof(state_msg_t);
                break;
            } else if (memcmp(raw, UART_RNG_MSG_HEADER, UART_HEADER_LENGTH) == 0) {
                message_length = sizeof(rng_msg_t);
                break;
            } else if (memcmp(raw, UART_TOF_MSG_HEADER, UART_HEADER_LENGTH) == 0) {
                message_length = sizeof(tof_msg_t);
                break;
            } else if (memcmp(raw, UART_SRV_MSG_HEADER, UART_HEADER_LENGTH) == 0) {
                message_length = sizeof(srv_msg_t);
                break;
            }

            trace_set(TRACE_UART_PROTO_RESYNC, true);

            discarded_length += 1;

            if ((discarded_length + UART_HEADER_LENGTH) > available_length) {
                remaining_tail = (available_length > discarded_length) ? (available_length - discarded_length) : 0;
                if (remaining_tail > 0) {
                    memmove(buffer, buffer + discarded_length, remaining_tail);
                }
                available_length = remaining_tail;
                discarded_length = 0;

                read_req = (available_length < UART_READ_SIZE) ? (UART_READ_SIZE - available_length) : UART_READ_SIZE;
                if (available_length + read_req > UART_BUFFER_LENGTH) {
                    available_length = 0;
                    read_req = UART_READ_SIZE;
                }

                trace_set(TRACE_UART_PROTO_READ, true);
                available_length += uart_read_async(
                    protocol->uart,
                    buffer + available_length,
                    read_req,
                    co_event_init(&protocol->done_event)
                );
                CO_WAIT(&protocol->done_event);
                trace_set(TRACE_UART_PROTO_READ, false);
            }
        } while (true);

        if (!message_length) {
            continue;
        }

        trace_set(TRACE_UART_PROTO_RESYNC, false);

        // Compact matched header to buffer[0] so total_length never overflows buffer[UART_BUFFER_LENGTH].
        if (discarded_length > 0) {
            remaining_tail = (available_length > discarded_length) ? (available_length - discarded_length) : 0;
            if (remaining_tail > 0) {
                memmove(buffer, buffer + discarded_length, remaining_tail);
            }
            available_length = remaining_tail;
            discarded_length = 0;
        }

        total_length = UART_HEADER_LENGTH + message_length + UART_CHECKSUM_LENGTH;

        if (total_length > UART_BUFFER_LENGTH) {
            available_length = 0;
            continue;
        }

        if (available_length < total_length) {
            read_req = total_length - available_length;
            trace_set(TRACE_UART_PROTO_READ, true);
            available_length += uart_read_async(
                protocol->uart,
                buffer + available_length,
                read_req,
                co_event_init(&protocol->done_event)
            );
            CO_WAIT(&protocol->done_event);
            trace_set(TRACE_UART_PROTO_READ, false);
        }

        raw = buffer;
        memcpy(&expected_crc, raw + UART_HEADER_LENGTH + message_length, sizeof(uint32_t));
        checksum = crc32CalculateBuffer(raw, UART_HEADER_LENGTH + message_length);

        if (checksum != expected_crc) {
            // Advance by 1 byte so a valid header embedded inside payload noise is never skipped.
            trace_set(TRACE_UART_PROTO_CHKFAIL, true);
            trace_set(TRACE_UART_PROTO_CHKFAIL, false);
            if (available_length > 1) {
                memmove(buffer, buffer + 1, available_length - 1);
                available_length -= 1;
            } else {
                available_length = 0;
            }
            continue;
        }

        // Copy validated frame into aligned rx_message (never mutate protocol->buffer past end).
        memset(&protocol->rx_message, 0, sizeof(protocol->rx_message));
        memcpy(protocol->rx_message.header, raw, UART_HEADER_LENGTH + message_length);
        protocol->rx_message.checksum = expected_crc;
        protocol->rx_message.recv_timestamp = time_get_us();

        // Preserve any trailing bytes from back-to-back messages.
        remaining_tail = (available_length > total_length) ? (available_length - total_length) : 0;
        if (remaining_tail > 0) {
            memmove(buffer, buffer + total_length, remaining_tail);
        }
        available_length = remaining_tail;

        trace_set(TRACE_UART_PROTO_MESSAGE, true);
        co_fn_push_start(
            &protocol->message_ctx,
            protocol->message_callback,
            (void *)&protocol->rx_message,
            co_event_init(&protocol->done_event)
        );
        CO_WAIT(&protocol->done_event);
        trace_set(TRACE_UART_PROTO_MESSAGE, false);
    }
}
CO_FN_END()

void uart_protocol_init(uart_protocol_t *protocol, uart_t* uart, co_fn_t message_callback) {
    protocol->uart = uart;
    protocol->message_callback = message_callback;
}

void uart_protocol_start(uart_protocol_t *protocol) {
    co_fn_push_start(&protocol->protocol_ctx, uart_protocol_task, (void *)protocol, NULL);
}

void uart_protocol_send_inference_async(uart_protocol_t *protocol, inference_stamped_msg_t *msg, pi_task_t *done_task) {
    uint32_t message_size = UART_HEADER_LENGTH + sizeof(inference_stamped_msg_t);
    memcpy(protocol->tx_message.header, UART_INFERENCE_STAMPED_MSG_HEADER, UART_HEADER_LENGTH);
    protocol->tx_message.inference_stamped = *msg;
    uart_write_async(protocol->uart, &protocol->tx_message, message_size, done_task);
}
