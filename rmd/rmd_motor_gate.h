#ifndef RMD_MOTOR_GATE_H
#define RMD_MOTOR_GATE_H

#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <sys/inotify.h>
#include <unistd.h>

#define RMD_MOTOR_ACTIVE_NAME "motors-active"
#define RMD_MOTOR_ACTIVE_DIR "/run"
#define RMD_MOTOR_ACTIVE_PATH RMD_MOTOR_ACTIVE_DIR "/" RMD_MOTOR_ACTIVE_NAME

typedef struct {
	int fd;
	int64_t settle_us;
	int64_t blocked_until;
	unsigned generation;
	bool active;
} rmd_motor_gate_t;

static inline void rmd_motor_gate_init(rmd_motor_gate_t *gate, int settle_ms)
{
	memset(gate, 0, sizeof(*gate));
	gate->fd = -1;
	if (settle_ms <= 0)
		return;
	gate->settle_us = (int64_t)settle_ms * 1000;
	gate->fd = inotify_init1(IN_NONBLOCK | IN_CLOEXEC);
	if (gate->fd >= 0 &&
	    inotify_add_watch(gate->fd, RMD_MOTOR_ACTIVE_DIR,
			      IN_CREATE | IN_DELETE | IN_MOVED_TO | IN_MOVED_FROM) < 0) {
		close(gate->fd);
		gate->fd = -1;
	}
}

static inline bool rmd_motor_gate_poll(rmd_motor_gate_t *gate, int64_t now)
{
	if (gate->settle_us == 0)
		return false;
	bool changed = false;
	if (gate->fd >= 0) {
		/* Catch complete moves between polls even when the flag is already gone. */
		for (int batch = 0; batch < 4; batch++) {
			char buffer[4096];
			ssize_t count = read(gate->fd, buffer, sizeof(buffer));
			if (count < 0 && errno == EINTR)
				continue;
			if (count <= 0)
				break;
			for (size_t offset = 0; offset + sizeof(struct inotify_event) <= (size_t)count;) {
				struct inotify_event event;
				memcpy(&event, buffer + offset, sizeof(event));
				offset += sizeof(event);
				if (event.len > (size_t)count - offset)
					break;
				if ((event.mask & IN_Q_OVERFLOW) ||
				    (event.len >= sizeof(RMD_MOTOR_ACTIVE_NAME) &&
				     memcmp(buffer + offset, RMD_MOTOR_ACTIVE_NAME,
					    sizeof(RMD_MOTOR_ACTIVE_NAME)) == 0))
					changed = true;
				offset += event.len;
			}
		}
	}

	const bool active = access(RMD_MOTOR_ACTIVE_PATH, F_OK) == 0;
	if (changed || active != gate->active) {
		gate->generation++;
		gate->active = active;
		gate->blocked_until = now + gate->settle_us;
	}
	return active || now < gate->blocked_until;
}

static inline void rmd_motor_gate_close(rmd_motor_gate_t *gate)
{
	if (gate->fd >= 0)
		close(gate->fd);
}

#endif
