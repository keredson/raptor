#include <rss_ipc.h>
#include <poll.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include "motor_status.h"
#include "../../rvd/rvd_detection_osd.h"

int motion_rvd_request(const char *request, char **response)
{
	return rss_ctrl_send_command_alloc("/var/run/rss/rvd.sock", request, response, 1500);
}

int motion_overlay_submit(const char *json)
{
	int fd = socket(AF_UNIX, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
	if (fd < 0)
		return -1;
	struct sockaddr_un addr = {.sun_family = AF_UNIX, .sun_path = RVD_DETECTION_OSD_SOCKET};
	size_t length = strlen(json);
	ssize_t sent = sendto(fd, json, length, MSG_DONTWAIT, (struct sockaddr *)&addr, sizeof(addr));
	close(fd);
	return sent == (ssize_t)length ? 0 : -1;
}

struct motor_request {
	char command, type;
	int32_t x, got_x, y, got_y, speed;
};

_Static_assert(sizeof(struct motor_request) == 24, "unexpected motors request ABI");
_Static_assert(sizeof(struct t120_motor_status) == 28, "unexpected motors status ABI");

static int motor_exchange(const struct motor_request *request, void *reply,
			  size_t length, int timeout_ms)
{
	int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
	if (fd < 0)
		return -1;
	struct sockaddr_un addr = {.sun_family = AF_UNIX, .sun_path = "/dev/md"};
	int rc = -1;
	if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) == 0 &&
	    send(fd, request, sizeof(*request), MSG_NOSIGNAL) == (ssize_t)sizeof(*request)) {
		struct pollfd ready = {.fd = fd, .events = POLLIN};
		if (poll(&ready, 1, timeout_ms) == 1 &&
		    recv(fd, reply, length, 0) == (ssize_t)length)
			rc = 0;
	}
	close(fd);
	return rc;
}

int motion_motor_status(struct t120_motor_status *status)
{
	const struct motor_request request = {.command = 'i'};
	return motor_exchange(&request, status, sizeof(*status), 25);
}

int motion_motor_move(const struct t120_motor_status *expected, int pan, int tilt, int speed)
{
	const struct motor_request request = {
		.command = 't', .x = pan, .got_x = expected->pan,
		.y = tilt, .got_y = expected->tilt, .speed = speed,
	};
	int32_t accepted;
	if (motor_exchange(&request, &accepted, sizeof(accepted), 150) != 0)
		return -1;
	return accepted == 1 ? 1 : 0;
}
