#ifndef T120_MOTOR_STATUS_H
#define T120_MOTOR_STATUS_H

#include <stdint.h>

/* Thingino motors-daemon's binary reply to the initial-parameters query. */
struct t120_motor_status {
    int32_t pan, tilt, state, speed;
    uint32_t pan_max, tilt_max, inversion;
};

#ifdef __cplusplus
extern "C" {
#endif
int motion_motor_status(struct t120_motor_status *status);
/* Returns 1 for acceptance, 0 for rejection, and -1 if no reply arrived. */
int motion_motor_move(const struct t120_motor_status *expected, int pan, int tilt, int speed);
#ifdef __cplusplus
}
#endif

#endif
