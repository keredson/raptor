#ifndef FRAMING_JSON_H
#define FRAMING_JSON_H

#include "framing_tracker.h"

#include <cJSON.h>

namespace framing {

inline cJSON* decision_row(int64_t timestamp, const Decision& decision)
{
    cJSON* row = cJSON_CreateObject();
    cJSON_AddStringToObject(row, "type", "framing");
    cJSON_AddNumberToObject(row, "frame_timestamp_us", timestamp);
    const auto& shift = decision.camera_shift_px;
    cJSON_AddStringToObject(row, "action", shift[0] || shift[1] ? "would_move" : "hold");
    cJSON_AddItemToObject(row, "camera_shift_px", cJSON_CreateFloatArray(shift.data(), shift.size()));
    cJSON_AddNumberToObject(row, "active_tracks", decision.active_tracks);
    if (decision.edge_recovery_track)
        cJSON_AddNumberToObject(row, "edge_recovery_track", decision.edge_recovery_track);
    cJSON* risk = cJSON_AddArrayToObject(row, "at_risk");
    for (unsigned id : decision.at_risk)
        cJSON_AddItemToArray(risk, cJSON_CreateNumber(id));
    return row;
}

}

#endif
