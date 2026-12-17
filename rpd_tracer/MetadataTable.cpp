// Copyright (C) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#include "Table.h"

#include <thread>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>
#include <dirent.h>
#include <unistd.h>

#include "Utility.h"

#if defined(RPD_HAVE_ROCM) && __has_include(<hip/hip_version.h>)
#include <hip/hip_version.h>
#define RPD_HIP_VERSION_AVAILABLE 1
#endif
#if defined(RPD_HAVE_ROCPROFILER_SDK) && __has_include(<rocprofiler-sdk/version.h>)
#include <rocprofiler-sdk/version.h>
#define RPD_SDK_VERSION_AVAILABLE 1
#endif
#if defined(RPD_HAVE_CUDA) && __has_include(<cuda.h>)
#include <cuda.h>
#define RPD_CUDA_VERSION_AVAILABLE 1
#endif
#if defined(RPD_HAVE_CUDA) && __has_include(<cupti_version.h>)
#include <cupti_version.h>
#define RPD_CUPTI_VERSION_AVAILABLE 1
#endif

extern char **environ;

using rpdtracer::MetadataTable;

namespace rpdtracer {

class MetadataTablePrivate
{
public:
    MetadataTablePrivate(MetadataTable *cls) : p(cls) {} 

    sqlite3_stmt *sessionInsert = nullptr;
    sqlite3_stmt *metaInsert = nullptr;

    sqlite3_int64 sessionId;
    void createSession();

    MetadataTable *p;
};

int sessionCallback(void *data, int argc, char **argv, char **colName)
{
    if (data == nullptr || argc < 1 || argv == nullptr || argv[0] == nullptr)
        return 0;
    sqlite3_int64 &sessionId = *(sqlite3_int64*)data;
    sessionId = atoll(argv[0]);
    return 0;
}

MetadataTable::MetadataTable(const char *basefile)
: Table(basefile)
, d(new MetadataTablePrivate(this))
{
    sqlite3_prepare_v2(m_connection, "INSERT INTO rocpd_metadata(tag, value) VALUES (?,?)", -1, &d->metaInsert, NULL);
    d->createSession();
}

MetadataTable::~MetadataTable()
{
    if (d->metaInsert)
        sqlite3_finalize(d->metaInsert);
    if (d->sessionInsert)
        sqlite3_finalize(d->sessionInsert);
    delete d;
}

void MetadataTable::flush()
{
}

void MetadataTable::finalize()
{
}

void MetadataTable::insert(const std::string &tag, const std::string &value)
{
    sqlite3_exec(m_connection, "BEGIN", NULL, NULL, NULL);
    sqlite3_bind_text(d->metaInsert, 1, tag.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(d->metaInsert, 2, value.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_step(d->metaInsert);
    sqlite3_reset(d->metaInsert);
    sqlite3_exec(m_connection, "END", NULL, NULL, NULL);
}

sqlite3_int64 MetadataTable::sessionId()
{
	return d->sessionId;
}

static std::string readFile(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f)
        return {};
    char buf[4096];
    std::string out;
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), f)) > 0)
        out.append(buf, n);
    fclose(f);
    return out;
}

static void trimTrailing(std::string &s)
{
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ' || s.back() == '\t'))
        s.pop_back();
}

static std::string readTrimmed(const std::string &path)
{
    std::string s = readFile(path.c_str());
    trimTrailing(s);
    return s;
}

static std::string sysfsValue(const std::string &path, const std::string &key)
{
    std::string content = readFile(path.c_str());
    size_t pos = 0;
    while (pos < content.size()) {
        size_t end = content.find('\n', pos);
        if (end == std::string::npos)
            end = content.size();
        std::string line = content.substr(pos, end - pos);
        pos = end + 1;
        if (line.compare(0, key.size(), key) != 0)
            continue;
        size_t rest = key.size();
        if (rest < line.size() && line[rest] != ' ' && line[rest] != '\t' && line[rest] != ':')
            continue;
        if (rest < line.size() && line[rest] == ':')
            ++rest;
        while (rest < line.size() && (line[rest] == ' ' || line[rest] == '\t'))
            ++rest;
        std::string value = line.substr(rest);
        trimTrailing(value);
        return value;
    }
    return {};
}

static std::string captureStartUtc()
{
    timespec ts{};
    clock_gettime(CLOCK_REALTIME, &ts);
    tm utc{};
    gmtime_r(&ts.tv_sec, &utc);
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%04d-%02d-%02dT%02d:%02d:%02d.%03ldZ",
        utc.tm_year + 1900, utc.tm_mon + 1, utc.tm_mday,
        utc.tm_hour, utc.tm_min, utc.tm_sec, ts.tv_nsec / 1000000);
    return buf;
}

static std::string jsonEscape(const std::string &s)
{
    std::string out;
    for (char c : s) {
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (static_cast<unsigned char>(c) < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                out += buf;
            }
            else
                out += c;
        }
    }
    return out;
}

static std::string devicePropertiesJson()
{
    std::vector<std::string> devices;

    DIR *dir = opendir("/sys/class/kfd/kfd/topology/nodes");
    if (dir) {
        std::vector<int> nodes;
        struct dirent *ent;
        while ((ent = readdir(dir)) != nullptr) {
            char *end = nullptr;
            long id = std::strtol(ent->d_name, &end, 10);
            if (end == ent->d_name || *end != '\0')
                continue;
            nodes.push_back(static_cast<int>(id));
        }
        closedir(dir);
        std::sort(nodes.begin(), nodes.end());

        for (int node : nodes) {
            std::string props = "/sys/class/kfd/kfd/topology/nodes/" + std::to_string(node) + "/properties";
            std::string simdCount = sysfsValue(props, "simd_count");
            if (simdCount.empty() || simdCount == "0")
                continue;
            std::string minor = sysfsValue(props, "drm_render_minor");
            std::string devDir = "/sys/class/drm/renderD" + minor + "/device/";

            std::string obj = "{\"id\":" + std::to_string(devices.size());
            obj += ",\"name\":\"" + jsonEscape(readTrimmed(devDir + "product_name")) + "\"";
            auto add = [&](const char *key, const std::string &value) {
                if (!value.empty())
                    obj += std::string(",\"") + key + "\":" + value;
            };
            add("totalGlobalMem", readTrimmed(devDir + "mem_info_vram_total"));
            add("warpSize", sysfsValue(props, "wave_front_size"));
            add("gfxTargetVersion", sysfsValue(props, "gfx_target_version"));
            add("simdCount", simdCount);
            add("simdPerCu", sysfsValue(props, "simd_per_cu"));
            add("ldsSizeInKb", sysfsValue(props, "lds_size_in_kb"));
            add("maxEngineClkFcompute", sysfsValue(props, "max_engine_clk_fcompute"));
            add("vendorId", sysfsValue(props, "vendor_id"));
            add("deviceId", sysfsValue(props, "device_id"));
            add("fwVersion", sysfsValue(props, "fw_version"));
            add("numXcc", sysfsValue(props, "num_xcc"));
            obj += "}";
            devices.push_back(obj);
        }
    }

    if (devices.empty()) {
        DIR *ndir = opendir("/proc/driver/nvidia/gpus");
        if (ndir) {
            std::vector<std::string> gpus;
            struct dirent *ent;
            while ((ent = readdir(ndir)) != nullptr) {
                if (ent->d_name[0] != '.')
                    gpus.push_back(ent->d_name);
            }
            closedir(ndir);
            std::sort(gpus.begin(), gpus.end());
            for (const std::string &gpu : gpus) {
                std::string info = "/proc/driver/nvidia/gpus/" + gpu + "/information";
                std::string obj = "{\"id\":" + std::to_string(devices.size());
                obj += ",\"name\":\"" + jsonEscape(sysfsValue(info, "Model")) + "\"}";
                devices.push_back(obj);
            }
        }
    }

    if (devices.empty())
        return {};
    std::string out = "[";
    for (size_t i = 0; i < devices.size(); ++i) {
        if (i)
            out += ",";
        out += devices[i];
    }
    out += "]";
    return out;
}

void MetadataTable::writeCaptureInfo()
{
    const std::string scope = ":pid=" + std::to_string(GetPid());
    auto put = [&](const std::string &tag, const std::string &value) {
        insert(tag + scope, value);
    };

    put("capture_start_utc", captureStartUtc());

    char host[256] = {};
    if (gethostname(host, sizeof(host) - 1) == 0)
        put("hostname", host);

    std::string cmdline = readFile("/proc/self/cmdline");
    for (char &c : cmdline)
        if (c == '\0')
            c = ' ';
    trimTrailing(cmdline);
    if (!cmdline.empty())
        put("cmdline", cmdline);

    static const char *const rankVars[] = {
        "RANK", "OMPI_COMM_WORLD_RANK", "PMI_RANK", "SLURM_PROCID",
        "RPDT_CLOCKSYNC_RANK", "MV2_COMM_WORLD_RANK"
    };
    for (const char *rankVar : rankVars) {
        const char *value = getenv(rankVar);
        if (value && *value) {
            put("rank", value);
            break;
        }
    }

#ifdef RPD_TRACER_BUILD_ID
    put("rpd_tracer_build_id", RPD_TRACER_BUILD_ID);
#else
    put("rpd_tracer_build_id", "unknown");
#endif

    std::string driver = readTrimmed("/sys/module/amdgpu/version");
    if (!driver.empty())
        put("amdgpu_driver", driver);

    std::string props = devicePropertiesJson();
    if (!props.empty())
        put("deviceProperties", props);

#ifdef RPD_SDK_VERSION_AVAILABLE
    put("rocprofiler-sdk_version", ROCPROFILER_VERSION_STRING);
#endif
#ifdef RPD_HIP_VERSION_AVAILABLE
    put("hip_runtime_version", std::to_string(HIP_VERSION));
#endif
#ifdef RPD_ROCM_VERSION
    put("hip_driver_version", RPD_ROCM_VERSION);
#endif
#ifdef RPD_CUDA_VERSION_AVAILABLE
    put("cuda_runtime_version", std::to_string(CUDA_VERSION));
#endif
#ifdef RPD_CUPTI_VERSION_AVAILABLE
    put("cupti_version", std::to_string(CUPTI_API_VERSION));
#endif
    std::string nvDriver = readFile("/proc/driver/nvidia/version");
    size_t newline = nvDriver.find('\n');
    if (newline != std::string::npos)
        nvDriver.resize(newline);
    trimTrailing(nvDriver);
    if (!nvDriver.empty())
        put("cuda_driver_version", nvDriver);

    static const char *const envPrefixes[] = {
        "RPDT_", "HIP_", "ROCR_", "HSA_", "OMPI_", "PMI_", "SLURM_", "MV2_",
        "PT_PROFILER_", "CUDA_"
    };
    static const char *const envExact[] = {"RANK", "LOCAL_RANK", "WORLD_SIZE"};
    for (char **entry = environ; entry && *entry; ++entry) {
        std::string line(*entry);
        size_t eq = line.find('=');
        if (eq == std::string::npos)
            continue;
        std::string key = line.substr(0, eq);
        bool allowed = false;
        for (const char *prefix : envPrefixes) {
            if (key.compare(0, std::strlen(prefix), prefix) == 0) {
                allowed = true;
                break;
            }
        }
        if (!allowed) {
            for (const char *exact : envExact) {
                if (key == exact) {
                    allowed = true;
                    break;
                }
            }
        }
        if (allowed)
            put("env." + key, line.substr(eq + 1));
    }
}


void MetadataTablePrivate::createSession()
{
    int ret;
    sqlite3_exec(p->m_connection, "BEGIN EXCLUSIVE TRANSACTION", NULL, NULL, NULL);
    // get or create session count property

    sqlite3_int64 sessionId = -1;
    char *error_msg = nullptr;
    ret = sqlite3_exec(p->m_connection, "SELECT value FROM rocpd_metadata WHERE tag = 'session_count'", &sessionCallback, &sessionId, &error_msg);
    sqlite3_free(error_msg);
    error_msg = nullptr;
    if (sessionId == -1) {
        sessionId = 0;
        ret = sqlite3_exec(p->m_connection, "INSERT into rocpd_metadata(tag, value) VALUES ('session_count', 1)", NULL, NULL, &error_msg);
        sqlite3_free(error_msg);
        error_msg = nullptr;
    }
    else {
        char buff[4096];
        std::snprintf(buff, 4096, "UPDATE rocpd_metadata SET value = '%lld' WHERE tag = 'session_count'", sessionId + 1);
        ret = sqlite3_exec(p->m_connection, buff, NULL, NULL, &error_msg);
        sqlite3_free(error_msg);
        error_msg = nullptr;
    }

    sqlite3_exec(p->m_connection, "END TRANSACTION", NULL, NULL, NULL);

    //printf("Opening session: %lld\n", sessionId);
    fflush(stdout);

    this->sessionId = sessionId;
}

}  // namespace rpdtracer
