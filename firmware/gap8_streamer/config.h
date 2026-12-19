/*
 * config.h — Hardware Auto-Exposure enabled GAP8 streamer configuration
 * Overlay of vendor/nanocockpit/src/gap/examples/pulp-frontnet/config.h
 */

#ifndef __CONFIG_H__
#define __CONFIG_H__

/************************** GENERAL SETTINGS **************************/
#define VERBOSE

// Switch between onboard and offboard inference
#define NETWORK_ONBOARD_INFERENCE

// Disable network debug prints
#define NETWORK_VERBOSE (0)

/**************************** SOC SETTINGS ****************************/
#define SOC_VOLTAGE                 (1200)
#define SOC_FREQ_FC                 (246000000)
#define SOC_FREQ_CL                 (175000000)

#define BOARD                       (0)

/*************************** HIMAX SETTINGS ***************************/
// Frame resolution selection (2 = HALF -> 162x162 -> cropped 1px border -> 160x160)
#ifndef HIMAX_FORMAT
#define HIMAX_FORMAT               (2)
#endif

// Clock mode selection (0: MCLK mode)
#define HIMAX_ANA (0)
#define HIMAX_FQCY (6000000)
#define HIMAX_SYS_DIV (0)
#define HIMAX_REG_DIV (0)

// Himax image orientation (180 deg rotated for AI-deck mounting)
#define HIMAX_ORIENTATION (0x03)

// Himax auto-exposure
//  - 0: disabled (manual 10ms / 2x gain — dark indoors)
//  - 1: enabled (on-chip AE/AG targeting mean 0x3C = 60, matching wifi-img-streamer)
#ifndef HIMAX_AE
#define HIMAX_AE (1)
#endif

//// Himax manual exposure settings (used if HIMAX_AE == 0) ////
#ifndef HIMAX_INTEGRATION_MS
#define HIMAX_INTEGRATION_MS (10.0f)
#endif

#ifndef HIMAX_AGAIN
#define HIMAX_AGAIN          (0x10)
#endif

#define HIMAX_DGAIN          (0x0100)

// Himax desired frame rate [Hz]
#define HIMAX_FRAME_RATE    (30.0f)

/************************** CAMERA SETTINGS ***************************/
#define CAMERA_BUFFERS              (2)

#if HIMAX_FORMAT == 0 || HIMAX_FORMAT == 1
#define CAMERA_CROP_TOP    (2)
#define CAMERA_CROP_LEFT   (2)
#define CAMERA_CROP_RIGHT  (2)
#define CAMERA_CROP_BOTTOM (2)
#else
#define CAMERA_CROP_TOP    (1)
#define CAMERA_CROP_LEFT   (1)
#define CAMERA_CROP_RIGHT  (1)
#define CAMERA_CROP_BOTTOM (1)
#endif

/************************* STREAMER SETTINGS **************************/
#define STREAMER_RECEIVE_CHECKSUM

/*************************** GPIO SETTINGS ****************************/
#define GPIO_LED         PI_GPIO_A2_PAD_14_A2
#define GPIO_GAP8_RTT    PI_GPIO_A3_PAD_15_B1
#define GPIO_NINA_RTT    PI_GPIO_A18_PAD_32_A13
#define GPIO_I2C_SDA     PI_GPIO_A15_PAD_29_B34
#define GPIO_I2C_SCL     PI_GPIO_A16_PAD_30_D1
#define GPIO_TIMER0_CH0  PI_GPIO_A17_PAD_31_B11
#define GPIO_UART_RX     PI_GPIO_A24_PAD_38_B6
#define GPIO_UART_TX     PI_GPIO_A25_PAD_39_A7

/*************************** HIMAX SETTINGS ***************************/
#if BOARD == 0 // AI-deck
    #if HIMAX_ANA == 0 // MCLK mode
        #if SOC_FREQ_FC % HIMAX_FQCY != 0
            #error Desired HIMAX_FQCY cannot be generated from the current SOC_FREQ_FC
        #endif
    #elif HIMAX_ANA == 1 // OSC mode
        #define HIMAX_FQCY 12000000
        #define HIMAX_SYS_DIV 1
        #define HIMAX_REG_DIV 1
    #endif
#elif BOARD == 1 // GAPuino/lab
    #if HIMAX_ANA == 0
        #define HIMAX_FQCY 10000000
    #elif HIMAX_ANA == 1
        #define HIMAX_FQCY 10000000
        #define HIMAX_SYS_DIV 1
        #define HIMAX_REG_DIV 1
    #endif
    #undef GPIO_NINA_RTT
    #undef GPIO_GAP8_RTT
    #define GPIO_NINA_RTT PI_GPIO_A17_PAD_31_B11
    #define GPIO_GAP8_RTT PI_GPIO_A4_PAD_16_A44
#endif

#if HIMAX_FORMAT == 0
    #define HIMAX_WIDTH   (324)
    #define HIMAX_HEIGHT  (324)
#elif HIMAX_FORMAT == 1
    #define HIMAX_WIDTH   (324)
    #define HIMAX_HEIGHT  (244)
#elif HIMAX_FORMAT == 2
    #define HIMAX_WIDTH   (162)
    #define HIMAX_HEIGHT  (162)
#elif HIMAX_FORMAT == 3
    #define HIMAX_WIDTH   (162)
    #define HIMAX_HEIGHT  (122)
#endif

#define HIMAX_BPP  (1)

/************************** CAMERA SETTINGS ***************************/
#define CAMERA_CAPTURE_WIDTH   (HIMAX_WIDTH)
#define CAMERA_CAPTURE_HEIGHT  (HIMAX_HEIGHT - CAMERA_CROP_BOTTOM)
#define CAMERA_CAPTURE_BPP     (HIMAX_BPP)

#define CAMERA_CROP_WIDTH      (CAMERA_CAPTURE_WIDTH - CAMERA_CROP_LEFT - CAMERA_CROP_RIGHT)
#define CAMERA_CROP_HEIGHT     (CAMERA_CAPTURE_HEIGHT - CAMERA_CROP_TOP)
#define CAMERA_CROP_BPP        (1)

#endif // __CONFIG_H__
