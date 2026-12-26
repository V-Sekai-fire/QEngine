// The disk cache of Muse Glimmer's conversations (src/models/glimmer/capi_srv_kv_disk.inc) over the mock engine (glimmer_store_mock.h), no GPU:
//   g++ -std=c++20 -O2 -o /tmp/gd tests/glimmer_disk_unit.cpp src/models/glimmer/capi_srv.cpp -lpthread && /tmp/gd [random runs]
// Every step compares every K/V position it can see with the hash of the tokens up to it: a page or window that comes back wrong shows at once.
#include <cstring>
#include <filesystem>
#include <memory>
#include "glimmer_store_mock.h"

using namespace gl;
namespace fs = std::filesystem;
static int failed = 0;
static void res(const std::string& what, bool ok, const std::string& more = "") { printf("%-90s %s  %s\n", what.c_str(), ok ? "OK    " : "FAILED", more.c_str()), fflush(stdout), failed += !ok; }
static std::vector<int> text(int seed, int n) { std::mt19937 r(seed); std::vector<int> v(n); for (int& x : v) x = 10 + r() % 5000; return v; }
static std::vector<int> cat(std::vector<int> a, const std::vector<int>& b) { a.insert(a.end(), b.begin(), b.end()); return a; }
static const std::string DIR = (fs::temp_directory_path() / ("glimmer_disk_" + std::to_string(getpid()))).string();
static void set(const char* k, const std::string& v) { setenv(k, v.c_str(), 1); }

struct Server {                                               // one life of the server
    Engine e;
    std::unique_ptr<Sessions> s;
    int reused = 0, retries = 0;
    static Config config(int slots) { Config c; c.max_rows = 2048, c.slots = slots, c.pool_gb = 3000; return c; }
    Server(const std::string& build = "a", double host = 6, int slots = 4, std::vector<std::pair<std::string, uint64_t>> vectors = {}) : e(config(slots)), s(new Sessions(e, slots, (size_t)(host * 1e9))) {
        M.bad = M.rows = 0, M.rnd.seed(5), JOBS.clear();
        M.ids_of = [this](int slot) { for (auto& c : s->all()) if (c->slot == slot) return c->ids; throw std::runtime_error("ids_of"); };
        s->dk_init({build, "/none", "/none", vectors});
    }
    int start(const std::vector<int>& p, int sys, SteerRow st = {}) {
        while (s->dk_prepare(p.data(), (int)p.size(), st)) retries++, std::this_thread::sleep_for(std::chrono::milliseconds(1));
        const int i = s->begin(p.data(), (int)p.size(), sys, st, {});
        if (i < 0) throw std::runtime_error("no room");
        reused = s->reused(i);
        if (s->prefill(i, 1 << 30) != 1) throw std::runtime_error("prefill");
        s->first(i);
        return i;
    }
    std::vector<int> finish(int i, int n) {                   // the conversation with n more tokens
        for (int k = 1; k < n;) { std::vector<std::vector<int>> o; s->step({i}, o); if (o[0].empty()) break; k += (int)o[0].size(); }
        std::vector<int> all = s->running(i)->c->ids;
        s->release(i);
        return all;
    }
    std::vector<int> talk(const std::vector<int>& p, int sys, int n, SteerRow st = {}) { return finish(start(p, sys, st), n); }
    void save() { while (s->save_some(64)) {} s->dk_persist(), s->dk_wait(60), s->dk_reap(); }
    void end() { save(), save(), s.reset(); }                 // as the server's shutdown
};
static std::vector<fs::path> files() { std::vector<fs::path> v; for (auto& f : fs::directory_iterator(DIR)) if (f.path().extension() == ".glk") v.push_back(f.path()); return v; }
static void fresh() { fs::remove_all(DIR); }

static void restarts() {
    for (int late = 0; late < 2; late++) {
        LAZY = late;
        const std::string mode = late ? " (late copies)" : "";
        fresh();
        std::vector<int> h, want;
        { Server a; h = a.talk(text(1, 9000), 3000, 700); a.end(); }
        const auto next = cat(h, text(2, 300));
        set("GLIMMER_DISK_CACHE", "");
        { Server a; want = a.talk(next, 3000, 200); }
        set("GLIMMER_DISK_CACHE", DIR);
        { Server b; const auto got = b.talk(next, 3000, 200); res("a restart: the conversation goes on from its end, same text" + mode, b.reused >= (int)h.size() - 1 && got == want && !M.bad, std::to_string(b.reused) + " of " + std::to_string(next.size()) + " reused, " + std::to_string(M.bad) + " bad"); h = got; b.end(); }
        res("its new file takes the old one's place" + mode, files().size() == 1, std::to_string(files().size()));
        { Server b; auto p = h; p.resize(3000); b.talk(cat(p, text(4, 6000)), 3000, 40); res("another conversation behind the same system message" + mode, b.reused == 3000 && !M.bad, std::to_string(b.reused)); b.end(); }
        res("both have a file" + mode, files().size() == 2, std::to_string(files().size()));
        { Server b; b.talk(cat(h, text(5, 9)), 3000, 5); const int one = b.reused; auto p = h; p.resize(3000); b.talk(cat(cat(p, text(4, 6000)), text(6, 9)), 3000, 5);
          res("and both come back in one life" + mode, one >= (int)h.size() - 1 && b.reused > 3000 && !M.bad, std::to_string(one) + ", " + std::to_string(b.reused)); }
    }
    LAZY = false;
}
static void refusals() {
    fresh();
    std::vector<int> h;
    { Server a; h = a.talk(text(1, 5000), 0, 50); a.end(); }
    const auto next = cat(h, text(2, 50));
    { Server b("other"); b.talk(next, 0, 5); res("a file of another build: not used, not removed", b.reused == 0 && files().size() == 1 && !M.bad); }
    M.lora = 77;
    { Server b; b.talk(next, 0, 5); res("a file written without the LoRA: not used, not removed", b.reused == 0 && files().size() == 1 && !M.bad); }
    M.lora = 0;
    { Server b; Server c; c.talk(next, 0, 5); res("a second server in the directory runs without it", c.reused == 0 && !M.bad); }
    const auto f = files()[0];
    const auto keep = DIR + "/keep";
    fs::copy_file(f, keep);
    int bad = 0;
    std::mt19937 r(3);
    for (int k = 0; k < 6; k++) {                             // a flipped byte in the header, in the data; a cut file
        fs::copy_file(keep, f, fs::copy_options::overwrite_existing);
        const long size = (long)fs::file_size(f), head = size - size / (long)Engine::UNIT_B * (long)Engine::UNIT_B;
        if (k < 5) { const long at = k < 2 ? 12 + (long)(r() % (head - 12)) : head + (long)(r() % (Engine::UNIT_B * 40)); FILE* x = fopen(f.c_str(), "r+b"); fseek(x, at, SEEK_SET); const int c = fgetc(x); fseek(x, at, SEEK_SET); fputc(c ^ 64, x); fclose(x); }
        else fs::resize_file(f, size / 2);
        Server b;
        b.talk(next, 0, 5);
        bad += M.bad || b.reused != 0 || !files().empty();
    }
    res("damaged files are refused and removed, the prompt is computed", !bad, std::to_string(bad) + " of 6 bad");
    fresh(), fs::create_directories(DIR);
    for (const char* n : {"/0_1.glk.part", "/mine.txt"}) fclose(fopen((DIR + n).c_str(), "w"));
    { Server b; res("a crash's rest goes, other files stay", !fs::exists(DIR + "/0_1.glk.part") && fs::exists(DIR + "/mine.txt")); }
    { Server a; a.talk(text(9, 1500), 0, 5); a.end(); res("short conversations are not written", files().empty()); }
}
static void budget() {
    fresh(), set("GLIMMER_DISK_CACHE_GB", "0.6");
    { Server a; for (int i = 0; i < 6; i++) { a.talk(text(10 + i, 4000), 0, 20); a.save(); } a.end(); }
    uint64_t b = 0;
    for (auto& x : files()) b += fs::file_size(x);
    res("the limit holds", b <= 0.6 * (1ull << 30) && !files().empty(), std::to_string(files().size()) + " files, " + std::to_string(b / 1000000) + " MB");
    { Server v; v.talk(cat(text(15, 4000), text(1, 5)), 0, 5); const int last = v.reused; v.talk(cat(text(10, 4000), text(1, 5)), 0, 5); res("the least recently used went, the latest is there", last > 3000 && !v.reused && !M.bad, std::to_string(last)); }
    set("GLIMMER_DISK_CACHE_GB", "200");
}
static void steering() {
    fresh();
    SteerRow s; s.vec = 1, s.scale = .5f;
    SteerRow t = s; t.vec = 0;                                // the same vector in another start's order
    std::vector<int> h;
    { Server a("a", 6, 4, {{"x", 1}, {"y", 2}}); h = a.talk(text(1, 5000), 0, 50, s); a.end(); }
    const auto next = cat(h, text(2, 50));
    { Server b("a", 6, 4, {{"y", 2}}); b.talk(next, 0, 5); const int plain = b.reused; b.talk(next, 0, 5, t); res("steered: by the same vector only, whatever its number", plain == 0 && b.reused >= (int)h.size() - 1 && !M.bad, std::to_string(plain) + ", " + std::to_string(b.reused)); }
    { Server b("a", 6, 4, {{"y", 3}}); b.talk(next, 0, 5, t); res("a changed vector: its files are not used", b.reused == 0 && !M.bad); }
}
static void beside() {                                        // a read while another reply runs; leaving the card; eager
    fresh();
    std::vector<int> h;
    { Server a; h = a.talk(text(1, 9000), 0, 50); a.end(); }
    {
        Server b;
        const int i = b.start(text(7, 100), 0);
        b.s->dk_prepare(h.data(), 0, {});
        const auto p = cat(h, text(2, 20));
        const int first = b.s->dk_prepare(p.data(), (int)p.size(), {});
        std::vector<std::vector<int>> o;
        b.s->step({i}, o);                                    // the other reply goes on
        const int k = b.start(p, 0);
        res("read back beside a running reply, which goes on", first == 1 && !o[0].empty() && b.reused >= (int)h.size() - 1 && !M.bad, std::to_string(b.reused));
        b.finish(k, 5), b.finish(i, 20);
    }
    fresh();
    { Server a("a", 6, 1); a.talk(text(1, 4000), 0, 20); a.talk(text(2, 4000), 0, 20); a.s->dk_wait(60); res("a conversation that leaves the card is written", files().size() == 1, std::to_string(files().size())); }
    fresh(), set("GLIMMER_DISK_EAGER", "1");
    {
        Server a;
        auto x = a.talk(text(1, 4000), 0, 20);
        while (a.s->save_some(64)) {}
        a.s->dk_wait(60);
        const size_t one = files().size();
        x = a.talk(cat(x, text(2, 40)), 0, 20);
        while (a.s->save_some(64)) {}
        a.s->dk_wait(60), a.s->dk_reap();
        res("eager: a file after every reply, one per conversation", one == 1 && files().size() == 1);
        a.s->dk_wait(1);
        Conv* c = a.s->all()[0].get();
        res("eager: it holds the last turn", files()[0].string().find("_" + std::to_string(c->done) + ".glk") != std::string::npos);
    }
    unsetenv("GLIMMER_DISK_EAGER");
}
// random lives: conversations go on, part from each other, end in a crash (no save) or not; little host memory at times; few slots
static void random_lives(int runs) {
    int bad = 0;
    long long reused = 0, all = 0, retries = 0;
    std::string why;
    set("GLIMMER_DISK_CACHE_GB", "2"), set("GLIMMER_DISK_MIN_S", "0");
    for (int run = 0; run < runs; run++) {
        fresh();
        std::mt19937 r(100 + run);
        std::vector<std::vector<int>> hist{text(run, 3000)};
        LAZY = run & 1;
        try { for (int life = 0; life < 4; life++) {
            Server v("a", run % 3 ? 3 : 0.7, run % 2 ? 4 : 2);
            for (int turn = 0; turn < 7; turn++) {
                const int other = r() % 3 == 0 ? v.start(text(r(), 50 + r() % 3000), 0) : -1;
                auto p = hist[r() % hist.size()];
                if (r() % 4 == 0) p.resize(p.size() / 2 + r() % (p.size() / 2));
                p = cat(p, text(r(), 1 + r() % 1500));
                hist.push_back(v.talk(p, 3000, 1 + r() % 300)), reused += v.reused, all += p.size();
                if (other >= 0) v.finish(other, 1 + r() % 50);
                if (r() % 3 == 0) while (v.s->save_some(3)) {}
                if (r() % 3 == 0) v.s->dk_persist();
                if (r() % 4 == 0) v.s->squeeze((size_t)2e9, 0), v.s->dk_reap();
            }
            retries += v.retries, bad += M.bad > 0;
            if (r() % 3) v.end();
        } } catch (const std::exception& x) { bad++, why = x.what(); }
    }
    res(std::to_string(runs) + " random runs of four lives", !bad, std::to_string(bad) + " bad " + why + "; " + std::to_string(reused * 100 / std::max(1ll, all)) + " % of the tokens reused, " + std::to_string(retries) + " waits for a read");
}

int main(int argc, char** argv) {
    set("GLIMMER_DISK_CACHE", DIR);
    restarts(), refusals(), budget(), steering(), beside(), random_lives(argc > 1 ? atoi(argv[1]) : 4);
    fresh();
    printf(failed ? "%d failed\n" : "all passed\n", failed);
    return failed != 0;
}
