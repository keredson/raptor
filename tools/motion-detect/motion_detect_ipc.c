#include <rss_ipc.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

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
