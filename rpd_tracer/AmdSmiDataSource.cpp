/**************************************************************************
 * Copyright (c) 2022 - 2024 Advanced Micro Devices, Inc.
 **************************************************************************/
#include "AmdSmiDataSource.h"

#include <stdio.h>
#include <stdlib.h>
#include <fcntl.h>
#include <unistd.h>
#include <dirent.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <string>
#include <cstring>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <vector>

#include <sqlite3.h>

#include "DbResource.h"
#include "Logger.h"
#include "Utility.h"

using rpdtracer::AmdSmiDataSource;
using rpdtracer::AmdSmiDataSourcePrivate;


// ---- gpu_metrics decoding ----
//
// /sys/class/drm/cardN/device/gpu_metrics is a binary blob copied out of the
// amdgpu driver.  Its layout is defined only by the kernel-internal header
// drivers/gpu/drm/amd/include/kgd_pp_interface.h; there is no stable ABI.
// We deliberately do not link amdsmi / rocm_smi (init/finalize hygiene breaks
// our teardown), so we own this decoding.  The layout depends on both the GPU
// family and the driver version, so we never key on either: the 4-byte header
// (structure_size, format_revision, content_revision) selects the decoder.
//
//   - Every format_revision 1 content revision is supported.  Users are not
//     asked to upgrade their driver to get monitor data.
//   - v1.0 - v1.8: fixed-layout structs; each revision gets its own offsets.
//     structure_size must equal sizeof() of our copy, so a transcription
//     error is refused rather than misread.
//   - v1.9+: self-describing attribute list (encoded id/type/unit/instances
//     per value).  Unknown ids are skipped, so future revisions still parse.
//   - Any other format, or a blob that fails to parse, is reported once and
//     that GPU is disabled.  Never decode bytes we do not understand.
//   - The metric set is fixed and small (see s_metricNames); new fields that
//     appear in later revisions are not logged.
//   - Per-instance arrays (v1.4+: gfxclk per XCD, VCN activity, ...) are
//     reduced to one per-GPU value with max, so each metric keeps the same
//     meaning across all revisions (v1.1-v1.3 report a single value).
//   - Instantaneous fields only; accumulators are ignored (accumulation is
//     left to queries over the raw samples).
//
// Layouts mirror the kernel's kgd_pp_interface.h, transcribed from the amdsmi
// copy (rocm-systems@16257c0c8f1, projects/amdsmi/rocm_smi/include/rocm_smi/
// rocm_smi_gpu_metrics.h and rocm_smi_dyn_gpu_metrics.h).  Fields we do not
// read are still listed: they fix the offsets and sizeof() of what we do read.

namespace {

constexpr int GM_MAX_HBM_INSTANCES = 4;
constexpr int GM_MAX_XGMI_LINKS    = 8;
constexpr int GM_MAX_GFX_CLKS      = 8;
constexpr int GM_MAX_CLKS          = 4;
constexpr int GM_MAX_VCNS          = 4;
constexpr int GM_MAX_JPEG_ENGINES  = 32;
constexpr int GM_MAX_JPEG_ENG_V1   = 40;
constexpr int GM_MAX_XCC           = 8;
constexpr int GM_MAX_XCP           = 8;

struct gm_header {
    uint16_t structure_size;
    uint8_t  format_revision;
    uint8_t  content_revision;
};

struct gm_v1_0 {
    gm_header header;
    uint64_t system_clock_counter;
    uint16_t temperature_edge;
    uint16_t temperature_hotspot;
    uint16_t temperature_mem;
    uint16_t temperature_vrgfx;
    uint16_t temperature_vrsoc;
    uint16_t temperature_vrmem;
    uint16_t average_gfx_activity;
    uint16_t average_umc_activity;
    uint16_t average_mm_activity;
    uint16_t average_socket_power;
    uint32_t energy_accumulator;
    uint16_t average_gfxclk_frequency;
    uint16_t average_socclk_frequency;
    uint16_t average_uclk_frequency;
    uint16_t average_vclk0_frequency;
    uint16_t average_dclk0_frequency;
    uint16_t average_vclk1_frequency;
    uint16_t average_dclk1_frequency;
    uint16_t current_gfxclk;
    uint16_t current_socclk;
    uint16_t current_uclk;
    uint16_t current_vclk0;
    uint16_t current_dclk0;
    uint16_t current_vclk1;
    uint16_t current_dclk1;
    uint32_t throttle_status;
    uint16_t current_fan_speed;
    uint8_t  pcie_link_width;
    uint8_t  pcie_link_speed;
};

#define GM_V1_1_FIELDS                       \
    gm_header header;                        \
    uint16_t temperature_edge;               \
    uint16_t temperature_hotspot;            \
    uint16_t temperature_mem;                \
    uint16_t temperature_vrgfx;              \
    uint16_t temperature_vrsoc;              \
    uint16_t temperature_vrmem;              \
    uint16_t average_gfx_activity;           \
    uint16_t average_umc_activity;           \
    uint16_t average_mm_activity;            \
    uint16_t average_socket_power;           \
    uint64_t energy_accumulator;             \
    uint64_t system_clock_counter;           \
    uint16_t average_gfxclk_frequency;       \
    uint16_t average_socclk_frequency;       \
    uint16_t average_uclk_frequency;         \
    uint16_t average_vclk0_frequency;        \
    uint16_t average_dclk0_frequency;        \
    uint16_t average_vclk1_frequency;        \
    uint16_t average_dclk1_frequency;        \
    uint16_t current_gfxclk;                 \
    uint16_t current_socclk;                 \
    uint16_t current_uclk;                   \
    uint16_t current_vclk0;                  \
    uint16_t current_dclk0;                  \
    uint16_t current_vclk1;                  \
    uint16_t current_dclk1;                  \
    uint32_t throttle_status;                \
    uint16_t current_fan_speed;              \
    uint16_t pcie_link_width;                \
    uint16_t pcie_link_speed;                \
    uint16_t padding;                        \
    uint32_t gfx_activity_acc;               \
    uint32_t mem_activity_acc;               \
    uint16_t temperature_hbm[GM_MAX_HBM_INSTANCES];

struct gm_v1_1 {
    GM_V1_1_FIELDS
};

struct gm_v1_2 {
    GM_V1_1_FIELDS
    uint64_t firmware_timestamp;
};

struct gm_v1_3 {
    GM_V1_1_FIELDS
    uint64_t firmware_timestamp;
    uint16_t voltage_soc;
    uint16_t voltage_gfx;
    uint16_t voltage_mem;
    uint16_t padding1;
    uint64_t indep_throttle_status;
};

#undef GM_V1_1_FIELDS

struct gm_v1_4 {
    gm_header header;
    uint16_t temperature_hotspot;
    uint16_t temperature_mem;
    uint16_t temperature_vrsoc;
    uint16_t current_socket_power;
    uint16_t average_gfx_activity;
    uint16_t average_umc_activity;
    uint16_t vcn_activity[GM_MAX_VCNS];
    uint64_t energy_accumulator;
    uint64_t system_clock_counter;
    uint32_t throttle_status;
    uint32_t gfxclk_lock_status;
    uint16_t pcie_link_width;
    uint16_t pcie_link_speed;
    uint16_t xgmi_link_width;
    uint16_t xgmi_link_speed;
    uint32_t gfx_activity_acc;
    uint32_t mem_activity_acc;
    uint64_t pcie_bandwidth_acc;
    uint64_t pcie_bandwidth_inst;
    uint64_t pcie_l0_to_recov_count_acc;
    uint64_t pcie_replay_count_acc;
    uint64_t pcie_replay_rover_count_acc;
    uint64_t xgmi_read_data_acc[GM_MAX_XGMI_LINKS];
    uint64_t xgmi_write_data_acc[GM_MAX_XGMI_LINKS];
    uint64_t firmware_timestamp;
    uint16_t current_gfxclk[GM_MAX_GFX_CLKS];
    uint16_t current_socclk[GM_MAX_CLKS];
    uint16_t current_vclk0[GM_MAX_CLKS];
    uint16_t current_dclk0[GM_MAX_CLKS];
    uint16_t current_uclk;
    uint16_t padding;
};

struct gm_v1_5 {
    gm_header header;
    uint16_t temperature_hotspot;
    uint16_t temperature_mem;
    uint16_t temperature_vrsoc;
    uint16_t current_socket_power;
    uint16_t average_gfx_activity;
    uint16_t average_umc_activity;
    uint16_t vcn_activity[GM_MAX_VCNS];
    uint16_t jpeg_activity[GM_MAX_JPEG_ENGINES];
    uint64_t energy_accumulator;
    uint64_t system_clock_counter;
    uint32_t throttle_status;
    uint32_t gfxclk_lock_status;
    uint16_t pcie_link_width;
    uint16_t pcie_link_speed;
    uint16_t xgmi_link_width;
    uint16_t xgmi_link_speed;
    uint32_t gfx_activity_acc;
    uint32_t mem_activity_acc;
    uint64_t pcie_bandwidth_acc;
    uint64_t pcie_bandwidth_inst;
    uint64_t pcie_l0_to_recov_count_acc;
    uint64_t pcie_replay_count_acc;
    uint64_t pcie_replay_rover_count_acc;
    uint32_t pcie_nak_sent_count_acc;
    uint32_t pcie_nak_rcvd_count_acc;
    uint64_t xgmi_read_data_acc[GM_MAX_XGMI_LINKS];
    uint64_t xgmi_write_data_acc[GM_MAX_XGMI_LINKS];
    uint64_t firmware_timestamp;
    uint16_t current_gfxclk[GM_MAX_GFX_CLKS];
    uint16_t current_socclk[GM_MAX_CLKS];
    uint16_t current_vclk0[GM_MAX_CLKS];
    uint16_t current_dclk0[GM_MAX_CLKS];
    uint16_t current_uclk;
    uint16_t padding;
};

struct gm_xcp_v1_0 {
    uint32_t gfx_busy_inst[GM_MAX_XCC];
    uint16_t jpeg_busy[GM_MAX_JPEG_ENGINES];
    uint16_t vcn_busy[GM_MAX_VCNS];
    uint64_t gfx_busy_acc[GM_MAX_XCC];
};

struct gm_xcp_v1_1 {
    uint32_t gfx_busy_inst[GM_MAX_XCC];
    uint16_t jpeg_busy[GM_MAX_JPEG_ENGINES];
    uint16_t vcn_busy[GM_MAX_VCNS];
    uint64_t gfx_busy_acc[GM_MAX_XCC];
    uint64_t gfx_below_host_limit_acc[GM_MAX_XCC];
};

// The two library copies disagree on this struct: amdsmi (commit e0fa30b,
// "GPU metrics v1.9 support") appended temperature_xcd[] to it, rocm-smi-lib
// did not.  It is embedded in v1.8, so both v1.8 sizes are accepted below.
struct gm_xcp_v1_2 {
    uint32_t gfx_busy_inst[GM_MAX_XCC];
    uint16_t jpeg_busy[GM_MAX_JPEG_ENG_V1];
    uint16_t vcn_busy[GM_MAX_VCNS];
    uint64_t gfx_busy_acc[GM_MAX_XCC];
    uint64_t gfx_below_host_limit_ppt_acc[GM_MAX_XCC];
    uint64_t gfx_below_host_limit_thm_acc[GM_MAX_XCC];
    uint64_t gfx_low_utilization_acc[GM_MAX_XCC];
    uint64_t gfx_below_host_limit_total_acc[GM_MAX_XCC];
};

struct gm_xcp_v1_2_xcd {
    uint32_t gfx_busy_inst[GM_MAX_XCC];
    uint16_t jpeg_busy[GM_MAX_JPEG_ENG_V1];
    uint16_t vcn_busy[GM_MAX_VCNS];
    uint64_t gfx_busy_acc[GM_MAX_XCC];
    uint64_t gfx_below_host_limit_ppt_acc[GM_MAX_XCC];
    uint64_t gfx_below_host_limit_thm_acc[GM_MAX_XCC];
    uint64_t gfx_low_utilization_acc[GM_MAX_XCC];
    uint64_t gfx_below_host_limit_total_acc[GM_MAX_XCC];
    uint16_t temperature_xcd[GM_MAX_XCC];
};

struct gm_v1_6 {
    gm_header header;
    uint16_t temperature_hotspot;
    uint16_t temperature_mem;
    uint16_t temperature_vrsoc;
    uint16_t current_socket_power;
    uint16_t average_gfx_activity;
    uint16_t average_umc_activity;
    uint64_t energy_accumulator;
    uint64_t system_clock_counter;
    uint32_t accumulation_counter;
    uint32_t prochot_residency_acc;
    uint32_t ppt_residency_acc;
    uint32_t socket_thm_residency_acc;
    uint32_t vr_thm_residency_acc;
    uint32_t hbm_thm_residency_acc;
    uint32_t gfxclk_lock_status;
    uint16_t pcie_link_width;
    uint16_t pcie_link_speed;
    uint16_t xgmi_link_width;
    uint16_t xgmi_link_speed;
    uint32_t gfx_activity_acc;
    uint32_t mem_activity_acc;
    uint64_t pcie_bandwidth_acc;
    uint64_t pcie_bandwidth_inst;
    uint64_t pcie_l0_to_recov_count_acc;
    uint64_t pcie_replay_count_acc;
    uint64_t pcie_replay_rover_count_acc;
    uint32_t pcie_nak_sent_count_acc;
    uint32_t pcie_nak_rcvd_count_acc;
    uint64_t xgmi_read_data_acc[GM_MAX_XGMI_LINKS];
    uint64_t xgmi_write_data_acc[GM_MAX_XGMI_LINKS];
    uint64_t firmware_timestamp;
    uint16_t current_gfxclk[GM_MAX_GFX_CLKS];
    uint16_t current_socclk[GM_MAX_CLKS];
    uint16_t current_vclk0[GM_MAX_CLKS];
    uint16_t current_dclk0[GM_MAX_CLKS];
    uint16_t current_uclk;
    uint16_t num_partition;
    gm_xcp_v1_0 xcp_stats[GM_MAX_XCP];
    uint32_t pcie_lc_perf_other_end_recovery;
};

// v1.7 and v1.8 share a layout apart from the per-partition struct.
template <typename XCP>
struct gm_v1_7_8 {
    gm_header header;
    uint16_t temperature_hotspot;
    uint16_t temperature_mem;
    uint16_t temperature_vrsoc;
    uint16_t current_socket_power;
    uint16_t average_gfx_activity;
    uint16_t average_umc_activity;
    uint64_t mem_max_bandwidth;
    uint64_t energy_accumulator;
    uint64_t system_clock_counter;
    uint32_t accumulation_counter;
    uint32_t prochot_residency_acc;
    uint32_t ppt_residency_acc;
    uint32_t socket_thm_residency_acc;
    uint32_t vr_thm_residency_acc;
    uint32_t hbm_thm_residency_acc;
    uint32_t gfxclk_lock_status;
    uint16_t pcie_link_width;
    uint16_t pcie_link_speed;
    uint16_t xgmi_link_width;
    uint16_t xgmi_link_speed;
    uint32_t gfx_activity_acc;
    uint32_t mem_activity_acc;
    uint64_t pcie_bandwidth_acc;
    uint64_t pcie_bandwidth_inst;
    uint64_t pcie_l0_to_recov_count_acc;
    uint64_t pcie_replay_count_acc;
    uint64_t pcie_replay_rover_count_acc;
    uint32_t pcie_nak_sent_count_acc;
    uint32_t pcie_nak_rcvd_count_acc;
    uint64_t xgmi_read_data_acc[GM_MAX_XGMI_LINKS];
    uint64_t xgmi_write_data_acc[GM_MAX_XGMI_LINKS];
    uint16_t xgmi_link_status[GM_MAX_XGMI_LINKS];
    uint16_t padding;
    uint64_t firmware_timestamp;
    uint16_t current_gfxclk[GM_MAX_GFX_CLKS];
    uint16_t current_socclk[GM_MAX_CLKS];
    uint16_t current_vclk0[GM_MAX_CLKS];
    uint16_t current_dclk0[GM_MAX_CLKS];
    uint16_t current_uclk;
    uint16_t num_partition;
    XCP xcp_stats[GM_MAX_XCP];
    uint32_t pcie_lc_perf_other_end_recovery;
};

using gm_v1_7     = gm_v1_7_8<gm_xcp_v1_1>;
using gm_v1_8     = gm_v1_7_8<gm_xcp_v1_2>;
using gm_v1_8_xcd = gm_v1_7_8<gm_xcp_v1_2_xcd>;

// sizeof() of the amdsmi structs at the commit cited above.  The decoder
// requires structure_size to equal these.
static_assert(sizeof(gm_v1_0) == 80,       "gpu_metrics_v1_0 layout");
static_assert(sizeof(gm_v1_1) == 96,       "gpu_metrics_v1_1 layout");
static_assert(sizeof(gm_v1_2) == 104,      "gpu_metrics_v1_2 layout");
static_assert(sizeof(gm_v1_3) == 120,      "gpu_metrics_v1_3 layout");
static_assert(sizeof(gm_v1_4) == 288,      "gpu_metrics_v1_4 layout");
static_assert(sizeof(gm_v1_5) == 360,      "gpu_metrics_v1_5 layout");
static_assert(sizeof(gm_v1_6) == 1664,     "gpu_metrics_v1_6 layout");
static_assert(sizeof(gm_v1_7) == 2208,     "gpu_metrics_v1_7 layout");
static_assert(sizeof(gm_v1_8_xcd) == 4000, "gpu_metrics_v1_8 layout (amdsmi)");
static_assert(sizeof(gm_v1_8) == 4000 - GM_MAX_XCP * GM_MAX_XCC * sizeof(uint16_t),
              "gpu_metrics_v1_8 layout (rocm-smi-lib)");

// v1.9+ attribute encoding (AMDGPU_METRICS_ENC_ATTR).  Each record is a u64
// encoding followed by <instances> values of <type>.
constexpr uint64_t GM_ATTR_INST_MASK  = 0x3FF;
constexpr int      GM_ATTR_ID_SHIFT   = 10;
constexpr uint64_t GM_ATTR_ID_MASK    = 0x3FF;
constexpr int      GM_ATTR_TYPE_SHIFT = 20;
constexpr uint64_t GM_ATTR_TYPE_MASK  = 0xF;

// Attribute ids (AMDGPU_METRICS_ATTR_ID_*), only the ones we read.
enum : uint32_t {
    GM_ID_TEMPERATURE_HOTSPOT  = 0,
    GM_ID_TEMPERATURE_MEM      = 1,
    GM_ID_CURR_SOCKET_POWER    = 3,
    GM_ID_AVERAGE_GFX_ACTIVITY = 4,
    GM_ID_AVERAGE_UMC_ACTIVITY = 5,
    GM_ID_SYSTEM_CLOCK_COUNTER = 8,
    GM_ID_CURRENT_GFXCLK       = 33,
    GM_ID_CURRENT_UCLK         = 37,
    GM_ID_VCN_BUSY             = 42,
};


// ---- Decoded sample: the only values rpd reads, independent of revision ----

enum GpuField {
    F_GFX_ACTIVITY,
    F_UMC_ACTIVITY,
    F_MM_ACTIVITY,
    F_SCLK,
    F_MCLK,
    F_TEMP_EDGE,
    F_TEMP_HOTSPOT,
    F_TEMP_MEM,
    F_POWER,
    F_COUNT
};

struct GpuSample {
    uint64_t timestamp {0};
    bool     has[F_COUNT] {};
    int64_t  value[F_COUNT] {};

    // Multiple instances of a field are reduced with max.
    void put(GpuField f, int64_t v)
    {
        if (!has[f] || v > value[f]) {
            value[f] = v;
            has[f] = true;
        }
    }

    // All-ones is the driver's "not supported / not present" marker.
    template <typename T>
    void take(GpuField f, T v)
    {
        if (v == static_cast<T>(~T(0)))
            return;
        put(f, static_cast<int64_t>(v));
    }

    template <typename T, size_t N>
    void take(GpuField f, const T (&a)[N]) { for (const T &v : a) take(f, v); }
};


// ---- Per-revision field extraction ----

template <typename M>
void extract_v1_0_to_3(const M &m, GpuSample &s)
{
    s.timestamp = m.system_clock_counter;
    s.take(F_GFX_ACTIVITY, m.average_gfx_activity);
    s.take(F_UMC_ACTIVITY, m.average_umc_activity);
    s.take(F_MM_ACTIVITY,  m.average_mm_activity);
    s.take(F_SCLK,         m.current_gfxclk);
    s.take(F_MCLK,         m.current_uclk);
    s.take(F_TEMP_EDGE,    m.temperature_edge);
    s.take(F_TEMP_HOTSPOT, m.temperature_hotspot);
    s.take(F_TEMP_MEM,     m.temperature_mem);
    s.take(F_POWER,        m.average_socket_power);
}

template <typename M>
void extract_v1_4_to_5(const M &m, GpuSample &s)
{
    s.timestamp = m.system_clock_counter;
    s.take(F_GFX_ACTIVITY, m.average_gfx_activity);
    s.take(F_UMC_ACTIVITY, m.average_umc_activity);
    s.take(F_MM_ACTIVITY,  m.vcn_activity);
    s.take(F_SCLK,         m.current_gfxclk);
    s.take(F_MCLK,         m.current_uclk);
    s.take(F_TEMP_HOTSPOT, m.temperature_hotspot);
    s.take(F_TEMP_MEM,     m.temperature_mem);
    s.take(F_POWER,        m.current_socket_power);
}

template <typename M>
void extract_v1_6_to_8(const M &m, GpuSample &s)
{
    s.timestamp = m.system_clock_counter;
    s.take(F_GFX_ACTIVITY, m.average_gfx_activity);
    s.take(F_UMC_ACTIVITY, m.average_umc_activity);
    for (const auto &xcp : m.xcp_stats)
        s.take(F_MM_ACTIVITY, xcp.vcn_busy);
    s.take(F_SCLK,         m.current_gfxclk);
    s.take(F_MCLK,         m.current_uclk);
    s.take(F_TEMP_HOTSPOT, m.temperature_hotspot);
    s.take(F_TEMP_MEM,     m.temperature_mem);
    s.take(F_POWER,        m.current_socket_power);
}

template <typename M, typename F>
bool decodeFixed(const uint8_t *buf, size_t len, GpuSample &s, F extract)
{
    gm_header h;
    memcpy(&h, buf, sizeof(h));
    if (h.structure_size != sizeof(M) || len < sizeof(M))
        return false;
    M m;
    memcpy(&m, buf, sizeof(M));
    extract(m, s);
    return true;
}

const char *decodeAttrList(const uint8_t *buf, size_t len, GpuSample &s)
{
    static const uint8_t typeSize[] = {1, 1, 2, 2, 4, 4, 8, 8};
    static const bool typeSigned[]  = {false, true, false, true, false, true, false, true};

    size_t off = sizeof(gm_header);
    uint32_t count;
    if (len < off + sizeof(count))
        return "truncated attribute count";
    memcpy(&count, buf + off, sizeof(count));
    off += sizeof(count);

    bool haveTimestamp = false;
    for (uint32_t i = 0; i < count; ++i) {
        uint64_t enc;
        if (len - off < sizeof(enc))
            return "truncated attribute header";
        memcpy(&enc, buf + off, sizeof(enc));
        off += sizeof(enc);

        uint32_t inst = enc & GM_ATTR_INST_MASK;
        uint32_t id   = (enc >> GM_ATTR_ID_SHIFT) & GM_ATTR_ID_MASK;
        uint32_t type = (enc >> GM_ATTR_TYPE_SHIFT) & GM_ATTR_TYPE_MASK;
        if (type >= sizeof(typeSize))
            return "unknown attribute value type";
        if (inst == 0)
            return "attribute with zero instances";
        size_t tsz = typeSize[type];
        if ((len - off) / tsz < inst)
            return "truncated attribute values";

        GpuField f = F_COUNT;
        switch (id) {
        case GM_ID_TEMPERATURE_HOTSPOT:  f = F_TEMP_HOTSPOT; break;
        case GM_ID_TEMPERATURE_MEM:      f = F_TEMP_MEM; break;
        case GM_ID_CURR_SOCKET_POWER:    f = F_POWER; break;
        case GM_ID_AVERAGE_GFX_ACTIVITY: f = F_GFX_ACTIVITY; break;
        case GM_ID_AVERAGE_UMC_ACTIVITY: f = F_UMC_ACTIVITY; break;
        case GM_ID_CURRENT_GFXCLK:       f = F_SCLK; break;
        case GM_ID_CURRENT_UCLK:         f = F_MCLK; break;
        case GM_ID_VCN_BUSY:             f = F_MM_ACTIVITY; break;
        default: break;
        }

        if (id == GM_ID_SYSTEM_CLOCK_COUNTER) {
            if (tsz != 8)
                return "system_clock_counter is not 64-bit";
            memcpy(&s.timestamp, buf + off, 8);
            haveTimestamp = true;
        }
        else if (f != F_COUNT) {
            for (uint32_t k = 0; k < inst; ++k) {
                uint64_t raw = 0;
                memcpy(&raw, buf + off + k * tsz, tsz);
                int bits = int(tsz * 8);
                uint64_t allOnes = (bits >= 64) ? ~0ull : ((1ull << bits) - 1);
                if ((raw & allOnes) == allOnes)
                    continue;
                if (typeSigned[type] && bits < 64 && ((raw >> (bits - 1)) & 1))
                    raw |= ~allOnes;
                s.put(f, static_cast<int64_t>(raw));
            }
        }
        off += inst * tsz;
    }

    if (!haveTimestamp)
        return "no system_clock_counter attribute";
    return nullptr;
}

// Returns nullptr on success, otherwise a reason for refusing the blob.
const char *decodeGpuMetrics(const uint8_t *buf, size_t len, GpuSample &s)
{
    s = GpuSample();
    if (len < sizeof(gm_header))
        return "shorter than the header";
    gm_header h;
    memcpy(&h, buf, sizeof(h));
    if (h.structure_size > len)
        return "shorter than structure_size";
    if (h.format_revision != 1)
        return "unsupported format_revision";

    bool ok;
    switch (h.content_revision) {
    case 0: ok = decodeFixed<gm_v1_0>(buf, len, s, extract_v1_0_to_3<gm_v1_0>); break;
    case 1: ok = decodeFixed<gm_v1_1>(buf, len, s, extract_v1_0_to_3<gm_v1_1>); break;
    case 2: ok = decodeFixed<gm_v1_2>(buf, len, s, extract_v1_0_to_3<gm_v1_2>); break;
    case 3: ok = decodeFixed<gm_v1_3>(buf, len, s, extract_v1_0_to_3<gm_v1_3>); break;
    case 4: ok = decodeFixed<gm_v1_4>(buf, len, s, extract_v1_4_to_5<gm_v1_4>); break;
    case 5: ok = decodeFixed<gm_v1_5>(buf, len, s, extract_v1_4_to_5<gm_v1_5>); break;
    case 6: ok = decodeFixed<gm_v1_6>(buf, len, s, extract_v1_6_to_8<gm_v1_6>); break;
    case 7: ok = decodeFixed<gm_v1_7>(buf, len, s, extract_v1_6_to_8<gm_v1_7>); break;
    case 8: ok = decodeFixed<gm_v1_8>(buf, len, s, extract_v1_6_to_8<gm_v1_8>)
              || decodeFixed<gm_v1_8_xcd>(buf, len, s, extract_v1_6_to_8<gm_v1_8_xcd>);
            break;
    default:    // v1.9+: attribute list
        return decodeAttrList(buf, h.structure_size, s);
    }
    return ok ? nullptr : "structure_size does not match the known layout";
}

}  // namespace


// ---- Sysfs GPU device ----

struct GpuDevice {
    std::string metricsPath;    // e.g. /sys/class/drm/card0/device/gpu_metrics
    bool disabled {false};      // refused blob; reported once, never polled again
    bool valid {false};         // sample holds this poll's values
    GpuSample sample;
};


// ---- Private implementation ----

struct MetricSlot {
    int deviceIdx;
    uint32_t flag;
    std::string deviceType;
    std::string monitorType;
    int lastEmitted {INT_MIN};
    int deadband {0};
};

namespace rpdtracer {

class AmdSmiDataSourcePrivate
{
public:
    AmdSmiDataSourcePrivate(AmdSmiDataSource *cls) : p(cls) {}

    AmdSmiDataSource *p;

    std::mutex mutex;
    std::condition_variable cv;
    std::atomic<bool> loggingActive {false};
    DbResource *resource {nullptr};

    std::thread *worker {nullptr};
    std::atomic<bool> done {false};
    int periodUs {1000};    // 1000 Hz

    std::vector<GpuDevice*> devices;
    uint32_t enabledMetrics {AmdSmiDataSource::METRIC_DEFAULT};

    std::vector<MetricSlot> slots;

    void parseConfig();
    void buildSlots();
    void work();

    static bool collectSlot(MetricSlot &slot, const GpuSample &sample, sqlite3_int64 &valueOut);
};

}  // namespace rpdtracer


// ---- Config ----

static const struct { const char *name; uint32_t flag; } s_metricNames[] = {
    {"gpu_util",     AmdSmiDataSource::METRIC_GPU_UTIL},
    {"mem_util",     AmdSmiDataSource::METRIC_MEM_UTIL},
    {"mm_util",      AmdSmiDataSource::METRIC_MM_UTIL},
    {"sclk",         AmdSmiDataSource::METRIC_SCLK},
    {"mclk",         AmdSmiDataSource::METRIC_MCLK},
    {"temp_edge",    AmdSmiDataSource::METRIC_TEMP_EDGE},
    {"temp_hotspot", AmdSmiDataSource::METRIC_TEMP_HOTSPOT},
    {"temp_mem",     AmdSmiDataSource::METRIC_TEMP_MEM},
    {"power",        AmdSmiDataSource::METRIC_POWER},
    {"vram_used",    AmdSmiDataSource::METRIC_VRAM_USED},
};


void AmdSmiDataSourcePrivate::parseConfig()
{
    const char *val = getenv("RPDT_SMI_METRICS");
    if (val != nullptr) {
        if (strcmp(val, "all") == 0) {
            enabledMetrics = 0xFFFFFFFF;
            return;
        }
        if (strcmp(val, "none") == 0) {
            enabledMetrics = 0;
            return;
        }
        uint32_t flags = 0;
        std::string cfg(val);
        size_t pos = 0;
        while (pos < cfg.size()) {
            size_t end = cfg.find(',', pos);
            if (end == std::string::npos)
                end = cfg.size();
            std::string token = cfg.substr(pos, end - pos);
            while (!token.empty() && token.front() == ' ') token.erase(0, 1);
            while (!token.empty() && token.back() == ' ') token.pop_back();

            bool found = false;
            for (auto &m : s_metricNames) {
                if (token == m.name) {
                    flags |= m.flag;
                    found = true;
                    break;
                }
            }
            if (!found)
                fprintf(stderr, "rpd_tracer: unknown SMI metric '%s'\n", token.c_str());

            pos = end + 1;
        }
        enabledMetrics = flags;
    }

    const char *period = getenv("RPDT_SMI_PERIOD");
    if (period != nullptr) {
        int p = atoi(period);
        if (p > 0)
            periodUs = p;
    }
}


void AmdSmiDataSourcePrivate::buildSlots()
{
    using MF = AmdSmiDataSource::MetricFlag;
    struct MetricDef {
        uint32_t flag;
        const char *monitorType;
    };
    static const MetricDef defs[] = {
        {MF::METRIC_GPU_UTIL,     "gpu_util"},
        {MF::METRIC_MEM_UTIL,     "mem_util"},
        {MF::METRIC_MM_UTIL,      "mm_util"},
        {MF::METRIC_SCLK,         "sclk"},
        {MF::METRIC_MCLK,         "mclk"},
        {MF::METRIC_TEMP_EDGE,    "temp_edge"},
        {MF::METRIC_TEMP_HOTSPOT, "temp_hotspot"},
        {MF::METRIC_TEMP_MEM,     "temp_mem"},
        {MF::METRIC_POWER,        "power"},
        {MF::METRIC_VRAM_USED,    "vram_used"},
    };

    slots.clear();
    for (int i = 0; i < (int)devices.size(); ++i) {
        for (auto &def : defs) {
            if (enabledMetrics & def.flag) {
                if (def.flag == MF::METRIC_VRAM_USED)
                    continue;  // not available via gpu_metrics
                MetricSlot slot;
                slot.deviceIdx = i;
                slot.flag = def.flag;
                slot.deviceType = "gpu";
                slot.monitorType = def.monitorType;
                if (def.flag == MF::METRIC_POWER)
                    slot.deadband = 10;
                if (def.flag & (MF::METRIC_TEMP_EDGE | MF::METRIC_TEMP_HOTSPOT | MF::METRIC_TEMP_MEM))
                    slot.deadband = 2;
                slots.push_back(std::move(slot));
            }
        }
    }
}


// ---- Enumerate AMD GPUs via sysfs ----
// Sort by card number to match HIP device enumeration order (readdir order
// is arbitrary and does not match PCI bus order).
//
// KNOWN ISSUE: deviceId mapping vs profiling backends
//   We enumerate all physical GPUs via sysfs regardless of visibility masks
//   (ROCR_VISIBLE_DEVICES, HIP_VISIBLE_DEVICES).  Profiling backends
//   (roctracer, rocprofiler-sdk, etc.) report gpuId based on the runtime's
//   filtered and renumbered device list.  When GPUs are masked out, our
//   deviceId N may not correspond to the backend's gpuId N.
//
//   Potential solutions:
//   - Match on PCI BDF: sysfs provides it in device/uevent; backends can
//     query it from HSA agent info or HIP device properties.  A BDF-keyed
//     lookup would be backend-agnostic.
//   - Store PCI BDF in the monitor table alongside deviceId so consumers
//     can join on BDF rather than relying on index equality.
//   - Filter our enumeration using the visibility env vars, but the format
//     is complex (indices, UUIDs, ranges) and fragile.
//   Workaround: use contiguous GPU indices starting from 0 (e.g. 0,1,2)
//   when setting visibility masks.  Skipping or reordering breaks alignment.

static std::vector<GpuDevice*> enumerateGpus()
{
    std::vector<GpuDevice*> gpus;

    DIR *dir = opendir("/sys/class/drm");
    if (!dir)
        return gpus;

    std::vector<std::pair<int, std::string>> candidates;
    struct dirent *ent;
    while ((ent = readdir(dir)) != nullptr) {
        if (strncmp(ent->d_name, "card", 4) != 0)
            continue;
        const char *p = ent->d_name + 4;
        while (*p >= '0' && *p <= '9') ++p;
        if (*p != '\0')
            continue;

        int cardNum = atoi(ent->d_name + 4);
        std::string metricsPath = std::string("/sys/class/drm/") + ent->d_name + "/device/gpu_metrics";
        if (access(metricsPath.c_str(), R_OK) == 0)
            candidates.push_back({cardNum, std::move(metricsPath)});
    }
    closedir(dir);

    std::sort(candidates.begin(), candidates.end());

    for (auto &[num, path] : candidates) {
        auto *dev = new GpuDevice();
        dev->metricsPath = std::move(path);
        gpus.push_back(dev);
    }
    return gpus;
}


// ---- Factory ----

extern "C" {
    rpdtracer::DataSource *AmdSmiDataSourceFactory() { return new AmdSmiDataSource(); }
}  // extern "C"


// ---- DataSource interface ----

void AmdSmiDataSource::init()
{
    d = new AmdSmiDataSourcePrivate(this);
    d->parseConfig();

    if (d->enabledMetrics == 0)
        return;

    d->done = false;
    d->worker = new std::thread(&AmdSmiDataSourcePrivate::work, d);
}


void AmdSmiDataSource::end()
{
    if (d == nullptr)
        return;

    if (d->worker == nullptr) {
        delete d;
        d = nullptr;
        return;
    }

    d->done = true;
    d->cv.notify_one();
    d->worker->join();
    delete d->worker;

    if (d->resource) {
        d->resource->unlock();
        delete d->resource;
    }

    for (auto *gpu : d->devices)
        delete gpu;

    delete d;
    d = nullptr;
}


void AmdSmiDataSource::startTracing()
{
    std::unique_lock<std::mutex> lock(d->mutex);
    d->loggingActive = true;
    d->cv.notify_one();
}


void AmdSmiDataSource::stopTracing()
{
    std::unique_lock<std::mutex> lock(d->mutex);
    d->loggingActive = false;
    lock.unlock();

    Logger &logger = Logger::singleton();
    logger.monitorTable().endCurrentRuns(clocktime_ns());
}


// Runs still open stay open across a flush; they are written when the value
// next changes or when tracing stops.  Closing them here would cut every
// series at each periodic flush.
void AmdSmiDataSource::flush()
{
}


// ---- Read gpu_metrics ----

// Reads and decodes one device.  A read error skips this poll; a blob the
// decoder refuses disables the device for the rest of the run.
static void readGpuMetrics(GpuDevice &gpu)
{
    gpu.valid = false;
    if (gpu.disabled)
        return;

    int fd = open(gpu.metricsPath.c_str(), O_RDONLY);
    if (fd < 0)
        return;

    // structure_size is a u16, so the blob always fits.
    uint8_t buf[UINT16_MAX + 1];
    size_t len = 0;
    while (len < sizeof(buf)) {
        ssize_t n = read(fd, buf + len, sizeof(buf) - len);
        if (n < 0) {
            close(fd);
            return;
        }
        if (n == 0)
            break;
        len += size_t(n);
    }
    close(fd);

    const char *err = decodeGpuMetrics(buf, len, gpu.sample);
    if (err != nullptr) {
        unsigned fmt = len > 2 ? buf[2] : 0;
        unsigned content = len > 3 ? buf[3] : 0;
        fprintf(stderr, "rpd_tracer: %s: gpu_metrics v%u.%u (%zu bytes) not decoded: %s; "
                        "monitoring disabled for this GPU\n",
                gpu.metricsPath.c_str(), fmt, content, len, err);
        gpu.disabled = true;
        return;
    }
    gpu.valid = true;
}


// ---- Metric collection ----

bool AmdSmiDataSourcePrivate::collectSlot(MetricSlot &slot,
                                          const GpuSample &s,
                                          sqlite3_int64 &valueOut)
{
    using MF = AmdSmiDataSource::MetricFlag;
    GpuField f;

    switch (slot.flag) {
    case MF::METRIC_GPU_UTIL:     f = F_GFX_ACTIVITY; break;
    case MF::METRIC_MEM_UTIL:     f = F_UMC_ACTIVITY; break;
    case MF::METRIC_MM_UTIL:      f = F_MM_ACTIVITY; break;
    case MF::METRIC_SCLK:         f = F_SCLK; break;
    case MF::METRIC_MCLK:         f = F_MCLK; break;
    case MF::METRIC_TEMP_EDGE:    f = F_TEMP_EDGE; break;
    case MF::METRIC_TEMP_HOTSPOT: f = F_TEMP_HOTSPOT; break;
    case MF::METRIC_TEMP_MEM:     f = F_TEMP_MEM; break;
    case MF::METRIC_POWER:        f = F_POWER; break;
    default:
        return false;
    }
    if (!s.has[f])
        return false;
    int raw = int(s.value[f]);

    if (slot.deadband > 0 && slot.lastEmitted != INT_MIN) {
        if (abs(raw - slot.lastEmitted) < slot.deadband)
            return false;
    }
    slot.lastEmitted = raw;

    valueOut = raw;
    return true;
}


// ---- Worker thread ----

void AmdSmiDataSourcePrivate::work()
{
    devices = enumerateGpus();
    if (devices.empty())
        return;

    buildSlots();

    // Block until startTracing() fires.  Logger construction is complete
    // by that point, so Logger::singleton() is safe to call.
    {
        std::unique_lock<std::mutex> lock(mutex);
        cv.wait(lock, [&]{ return loggingActive || done.load(); });
    }
    if (done) return;

    Logger &logger = Logger::singleton();

    const char *dbfile = getenv("RPDT_FILENAME");
    if (dbfile == nullptr)
        dbfile = "./trace.rpd";
    resource = new DbResource(std::string(dbfile), std::string("amdsmi_logger_active"));
    bool haveResource = resource->tryLock();

    while (!done) {
        if (haveResource && loggingActive) {
            for (auto *gpu : devices)
                readGpuMetrics(*gpu);

            sqlite3_int64 value;
            for (auto &slot : slots) {
                const GpuDevice &gpu = *devices[slot.deviceIdx];
                if (!gpu.valid)
                    continue;
                if (collectSlot(slot, gpu.sample, value)) {
                    MonitorTable::row mrow;
                    mrow.deviceId = slot.deviceIdx;
                    mrow.deviceType = slot.deviceType;
                    mrow.monitorType = slot.monitorType;
                    mrow.start = gpu.sample.timestamp;
                    mrow.end = 0;
                    mrow.value = value;
                    logger.monitorTable().insert(mrow);
                }
            }
        }

        std::unique_lock<std::mutex> lock(mutex);
        if (done) break;
        auto waitTime = std::chrono::microseconds(
            haveResource ? periodUs : 1000000);
        cv.wait_for(lock, waitTime);

        if (!haveResource)
            haveResource = resource->tryLock();
    }
}
