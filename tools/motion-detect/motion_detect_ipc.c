#include <rss_ipc.h>

int motion_rvd_request(const char *request, char **response)
{
	return rss_ctrl_send_command_alloc("/var/run/rss/rvd.sock", request, response, 1500);
}
