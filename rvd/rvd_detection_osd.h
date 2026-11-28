#ifndef RVD_DETECTION_OSD_H
#define RVD_DETECTION_OSD_H

#define RVD_DETECTION_OSD_SOCKET "/var/run/rss/rvd-detection-osd.sock"
#define RVD_DETECTION_OSD_PACKET 8192

#ifdef RVD_T41_DETECTION_OSD
struct rvd_detection_osd;
struct rvd_detection_osd *rvd_detection_osd_open(rvd_state_t *st);
void rvd_detection_osd_poll(struct rvd_detection_osd *overlay, rvd_state_t *st);
void rvd_detection_osd_close(struct rvd_detection_osd *overlay, rvd_state_t *st);
#endif

#endif
