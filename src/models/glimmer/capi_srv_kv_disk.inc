// Muse Glimmer 1.5, conversations: disk cache tier (--disk-cache), after Flash-Next's (src/models/qfn/capi_kv_disk.inc).
// Holds: Sessions::dk_*. Piece of capi_srv.cpp.
//
// A tier under the host copies. Null (dk): off, and none of the code below runs. Only the thread of Sessions touches the index; the writer gets
// immutable blobs and returns results; a read runs on its own thread into blobs nobody else sees until dk_commit. A disk failure costs the cache,
// never a request: a failed read means a normal prefill, a failed write a conversation that stays in memory only.
// A blob is one unit of host memory: PAGE_UNITS of a global page (KV_SEG, positions [a, b)), WIN_UNITS of a window (END_STATE: the conversation's
// end, CK_STATE: another kept point; position a); `pend` counts the units.
static double now_ms() { return seconds() * 1e3; }
static double wall_s() { return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(); }

void Sessions::dk_count() {
    int n = 0;
    long long b = 0;
    for (auto& x : dk_idx)
        if (x.own) n++, b += (long long)x.bytes;
    dk_n = n, dk_b = b;
}
// (the index entry only: the file on disk was just replaced)
void Sessions::dk_drop_entry(const std::string& path) {
    for (auto it = dk_idx.begin(); it != dk_idx.end(); ++it)
        if (it->path == path) {
            dk_used -= std::min(dk_used, it->bytes);
            dk_idx.erase(it);
            return;
        }
}
void Sessions::dk_drop(const std::string& path) {
    const std::string p = path;                               // (it may be the entry's own)
    dk_drop_entry(p);
    unlink(p.c_str());
}
// room for `need` more bytes in the budget and on the disk (the LRU file goes first, also another configuration's), false
// without deleting anything when even that would not make room
bool Sessions::dk_room(uint64_t need) {
    if (need > dk_budget) return false;
    auto disk_short = [&](uint64_t extra) {
        struct statvfs v;
        if (statvfs(dk_dir.c_str(), &v) != 0) return false;
        return (uint64_t)v.f_bavail * v.f_frsize + extra < need + dk_inflight + dk_reserve;
    };
    uint64_t files = 0;
    for (auto& x : dk_idx) files += x.bytes;
    if (disk_short(files)) return false;
    while (dk_used + need > dk_budget || disk_short(0)) {
        auto lru = dk_idx.end();
        for (auto it = dk_idx.begin(); it != dk_idx.end(); ++it)
            if (lru == dk_idx.end() || it->last_s < lru->last_s) lru = it;
        if (lru == dk_idx.end()) return false;
        fprintf(stderr, "[glimmer] disk cache: removed %s (%.2f GB, least recently used)\n", lru->path.c_str(), lru->bytes / 1e9);
        dk_drop(lru->path);
    }
    dk_count();
    return true;
}
// what a file of this conversation would hold, as a value: a new blob, length or use means a new file
uint64_t Sessions::dk_sig(const Conv& c) {
    std::vector<uint64_t> v{(uint64_t)c.done, (uint64_t)c.used};
    for (auto& p : c.pages) v.push_back((uint64_t)(uintptr_t)p.second.b.get());
    for (auto& k : c.kept) v.push_back((uint64_t)(uintptr_t)k.b.get());
    return kvd::hash_bytes(v.data(), v.size() * 8) | 1;
}
// all of its global pages and a window are in host memory
bool Sessions::dk_whole(const Conv& c) {
    if (c.kept.empty() || c.kept.back().pos > c.done || (int)c.ids.size() < c.done) return false;
    for (int i = 0; i * PAGE < c.done; i++) {
        const auto q = c.pages.find(i);
        if (q == c.pages.end() || q->second.n < std::min(PAGE, c.done - i * PAGE)) return false;
    }
    return true;
}
// Queue a file of a conversation whose copy in host memory is whole: nothing is copied, the writer holds the blobs. Not a
// short one, nor one that another conversation has gone on from (that one's file has all but its last reply). force: the idle save / shutdown;
// else (it left the card) at most one file per conversation per GLIMMER_DISK_MIN_S, and not behind a slow disk: it stays in memory and the next
// save has it. eager ([disk-eager], after a reply): no GLIMMER_DISK_MIN_S, the same queue bound (a skipped one is written by the next reply's or
// the idle save), and the conversation's write in flight finishes (a newer one waits behind it and replaces only a queued one)
void Sessions::dk_enqueue(Conv& c, bool force, bool eager) {
    if (!dk || c.dk_no || c.busy || c.left || c.done < dk_min) return;
    const double t = now_ms();
    if (t < dk_retry_at) return;
    const uint64_t sig = dk_sig(c);
    if (sig == c.dk_sig || (!force && ((!eager && t - c.dk_ms < dk_min_ms) || dk->queued() >= 8)) || !dk_whole(c)) return;
    wait_copies();                                            // the writer reads what they bring
    kvd::Job j;
    j.key = c.id;
    j.m.fp = dk_fp;
    j.m.steer = dk_steer_id(c.steer);
    const int n = c.done;
    j.m.toks.assign(c.ids.begin(), c.ids.begin() + n);
    j.m.kv_n = n, j.m.ng = 1;
    auto add = [&](const Units& b, int kind, int x, int y) {
        for (int i = 0; i < (int)b->units.size(); i++) {
            kvd::BlobMeta bm;
            bm.kind = kind, bm.a = x, bm.b = y, bm.pend = i;
            bm.size.push_back(Engine::UNIT_B);
            j.m.blobs.push_back(std::move(bm));
            j.ptr.push_back({b->units[i]});
        }
        j.hold.push_back(b);
    };
    for (int i = 0; i * PAGE < n; i++) add(c.pages.at(i).b, kvd::KV_SEG, i * PAGE, std::min((i + 1) * PAGE, n));
    for (auto& k : c.kept) add(k.b, k.pos == n ? kvd::END_STATE : kvd::CK_STATE, k.pos, 0);
    const uint64_t need = kvd::data_bytes(j.m) + (uint64_t)n * 4 + j.m.blobs.size() * (uint64_t)(20 + 16) + dk_fp.size() + j.m.steer.size() + 64;
    if (!dk_room(need)) {
        if (t - dk_room_log > 60000) {
            dk_room_log = t;
            fprintf(stderr, "[glimmer] disk cache: no room for conversation %lld (%d tokens, %.2f GB; budget %.0f GB, %.2f GB used): it stays in memory only\n",
                    c.id, n, need / 1e9, dk_budget / (double)(1ull << 30), dk_used / 1e9);
        }
        return;
    }
    char name[64];
    // (the fingerprint in the name: the same text under another configuration is another file, never replaced by this one)
    snprintf(name, sizeof name, "/%016llx_%d.glk", (unsigned long long)(kvd::hash_bytes(c.ids.data(), (size_t)n * 4) ^ kvd::hash_bytes(dk_fp.data(), dk_fp.size()) ^
                                                            (j.m.steer.empty() ? 0 : kvd::hash_bytes(j.m.steer.data(), j.m.steer.size()))), n);
    j.path = dk_dir + name;
    j.old_path = c.dk_path;
    // eager: a write of this conversation still running finishes; this one replaces its file too, so that file goes when this
    // one is collected even if the conversation is gone by then (its own old_path is c.dk_path)
    if (eager) {
        std::string rp = dk->running_path(c.id);
        if (!rp.empty()) j.old_path = rp;
    }
    c.dk_sig = sig, c.dk_ms = t;
    dk_used += need, dk_inflight += need;
    dk->push(std::move(j), need, !eager);
}
// finished writes into the index, a finished read into host memory
void Sessions::dk_reap() {
    if (!dk) return;
    if (dk_load && dk_load->done.load()) dk_commit();
    for (kvd::Done& d : dk->take_done()) {
        dk_used -= std::min(dk_used, d.reserved);
        dk_inflight -= std::min(dk_inflight, d.reserved);
        Conv* c = nullptr;
        for (auto& x : convs_)
            if (x->id == d.key) c = x.get();
        if (d.ok) {
            dk_drop_entry(d.path);
            DkEnt en;
            en.path = d.path;
            en.bytes = d.m.data_off + d.m.total;
            en.last_s = wall_s();
            en.own = true;
            en.m = std::move(d.m);
            dk_used += en.bytes;
            dk_idx.push_back(std::move(en));
            // the file it replaces, also when another write came between
            if (!d.old_path.empty() && d.old_path != d.path) dk_drop(d.old_path);
            if (c) {
                if (!c->dk_path.empty() && c->dk_path != d.path) dk_drop(c->dk_path);
                c->dk_path = d.path;
            }
            dk_backoff = 60000, dk_retry_at = 0;
            fprintf(stderr, "[glimmer] disk cache: saved %zu tokens, %.2f GB in %.1f s (%s)\n", dk_idx.back().m.toks.size(), dk_idx.back().bytes / 1e9, d.ms / 1000.0, d.path.c_str());
        } else if (!d.cancelled) {
            if (c) c->dk_sig = 0;
            dk_retry_at = now_ms() + dk_backoff;
            fprintf(stderr, "[glimmer] disk cache: write failed (%s): %s; no new writes for %.0f s, the conversation stays in memory only\n", strerror(d.err), d.path.c_str(), dk_backoff / 1000.0);
            dk_backoff = std::min(dk_backoff * 2, 600000.0);
        }
    }
    dk_count();
}
// the selection of a vector as a file holds it (its index is valid only in this run); none: empty
std::string Sessions::dk_steer_id(const SteerRow& s) const {
    if (s.vec < 0 || s.vec >= (int)dk_vectors.size()) return "";
    return kvd::steer_id(dk_vectors[s.vec].first, dk_vectors[s.vec].second, s.mode, s.lo, s.hi, s.scale);
}
// the longest start a file offers for this prompt: its end (the whole conversation continues), else the last window in the match.
// Only files computed with this request's steering, as best() does for conversations
Sessions::DkPlan Sessions::dk_plan(const int* ids, int n, const SteerRow& steer) {
    DkPlan b;
    const double t = now_ms();
    const std::string want = dk_steer_id(steer);
    for (auto& x : dk_idx) {
        if (!x.own || t - x.fail_ms < 600000 || x.m.steer != want) continue;
        const std::vector<int>& k = x.m.toks;
        const int M = common(k, ids, std::min((int)k.size(), n));
        int L = 0;
        bool whole = false;
        for (auto& bl : x.m.blobs) {
            if (bl.kind == kvd::END_STATE && M == (int)k.size() && M < n && bl.a == M) L = M, whole = true;
            else if (bl.kind != kvd::KV_SEG && !whole && bl.a <= M && bl.a < n) L = std::max(L, bl.a);
        }
        if (L > b.L || (L == b.L && L > 0 && b.e && x.last_s > b.e->last_s)) b = DkPlan{&x, L, whole};
    }
    return b;
}
// Read a file (all of it when the conversation continues, else the rows below L and the window at L) in the background.
// Its blobs take host memory now, in the one eviction order; what they push out may be on disk too. false: not possible
bool Sessions::dk_begin(const DkPlan& pl, const SteerRow& steer) {
    auto l = std::make_unique<DkLoad>();
    l->path = pl.e->path, l->m = pl.e->m, l->L = pl.L, l->whole = pl.whole, l->steer = steer;
    const kvd::Meta& m = l->m;
    std::vector<size_t> use;                                  // the first blob of each page and window
    size_t tot = 0;
    const auto units = [&](size_t i) { return m.blobs[i].kind == kvd::KV_SEG ? Engine::PAGE_UNITS : Engine::WIN_UNITS; };
    for (size_t i = 0; i < m.blobs.size(); i += units(i)) {
        const kvd::BlobMeta& b = m.blobs[i];
        if (!(pl.whole || (b.kind == kvd::KV_SEG ? b.a < pl.L : b.a == pl.L))) continue;
        use.push_back(i), tot += units(i) * Engine::UNIT_AT;
    }
    auto refuse = [&](const char* why) {
        pl.e->fail_ms = now_ms();
        fprintf(stderr, "[glimmer] disk cache: %s not read back (%s, %.2f GB); the prompt prefills\n", l->path.c_str(), why, tot / 1e9);
        return false;
    };
    if (tot > host_.limit() * Engine::UNIT_AT) return refuse("larger than the host memory for conversations");
    if ((l->fd = open(l->path.c_str(), O_RDONLY | O_CLOEXEC)) < 0) return refuse(strerror(errno));
    for (size_t i : use) {
        Units h = host_take(units(i), nullptr, EVICT);
        if (!h) {
            close(l->fd);
            return refuse("no room in host memory");
        }
        l->items.emplace_back(i, std::move(h));
    }
    l->t0 = now_ms();
    DkLoad* p = l.get();
    try {
        p->th = std::thread([p] {
            bool ok = true, damaged = false;
            for (auto& it : p->items)
                for (size_t u = 0; ok && u < it.second->units.size(); u++) {
                    const size_t i = it.first + u;            // (every blob has UNIT_B bytes: dk_fits)
                    if (!kvd::read_all(p->fd, it.second->units[u], Engine::UNIT_B, p->m.data_off + i * (uint64_t)Engine::UNIT_B)) ok = false;
                    else if (kvd::hash_bytes(it.second->units[u], Engine::UNIT_B) != p->m.blobs[i].hash[0]) ok = false, damaged = true;
                }
#ifdef POSIX_FADV_DONTNEED
            posix_fadvise(p->fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
            close(p->fd);
            p->ok = ok, p->damaged = damaged;
            p->done = true;
        });
    } catch (const std::exception& ex) {
        close(l->fd);
        return refuse(ex.what());
    }
    dk_load = std::move(l);
    return true;
}
// the read is done: a conversation in host memory (slot -1), found by best() like any other, or the file refused
void Sessions::dk_commit() {
    std::unique_ptr<DkLoad> l = std::move(dk_load);
    l->th.join();
    const double ms = now_ms() - l->t0;
    DkEnt* en = nullptr;
    for (auto& x : dk_idx)
        if (x.path == l->path) en = &x;
    if (!l->ok) {
        fprintf(stderr, "[glimmer] disk cache: %s refused (%s): the prompt prefills\n", l->path.c_str(), l->damaged ? "checksum mismatch, file removed" : "read error");
        if (l->damaged) dk_drop(l->path);
        else if (en) en->fail_ms = now_ms();
        dk_count();
        return;
    }
    auto d = std::make_unique<Conv>();
    d->id = ++ids_, d->steer = l->steer, d->born = d->line = d->used = ++clock_;
    d->ids.assign(l->m.toks.begin(), l->m.toks.begin() + l->L);
    d->done = d->prompt = l->L;
    size_t bytes = 0;
    for (auto& it : l->items) {
        const kvd::BlobMeta& b = l->m.blobs[it.first];
        bytes += it.second->units.size() * Engine::UNIT_B;
        if (b.kind == kvd::KV_SEG) d->pages[b.a / PAGE] = {it.second, std::min(b.b, l->L) - b.a};
        else d->kept.push_back({b.a, it.second});
    }
    std::sort(d->kept.begin(), d->kept.end(), [](const Kept& a, const Kept& b) { return a.pos < b.pos; });
    d->dk_no = !l->whole;
    for (auto& x : convs_) d->dk_no |= x->dk_path == l->path;  // (one in memory that has gone another way since writes over this file)
    if (!d->dk_no) d->dk_path = l->path, d->dk_sig = dk_sig(*d);
    const long long id = d->id;
    convs_.push_back(std::move(d));
    utimensat(AT_FDCWD, l->path.c_str(), nullptr, 0);         // recently used
    if (en) en->last_s = wall_s();
    fprintf(stderr, "[glimmer] disk cache: conversation %lld read back, %d of %zu tokens, %.2f GB in %.2f s (%s)\n", id, l->L, l->m.toks.size(), bytes / 1e9, ms / 1000.0, l->path.c_str());
}
// Before a start picks its source: a file that beats what memory offers by at least dk_min tokens comes into host memory
// first. 0: go on (best() sees whatever is there now). 1: being read while other sequences run: the server tries again, they
// keep generating. With nothing else running this waits here. Never longer than GLIMMER_DISK_LOAD_S, then the prompt prefills
// and the read still ends in host memory.
int Sessions::dk_prepare(const int* ids, int n, const SteerRow& steer) {
    if (!dk) return 0;
    dk_reap();
    const DkPlan pl = dk_plan(ids, n, steer);
    if (!pl.e || pl.L < best(ids, n, steer).pos + dk_min) return 0;
    if (dk_load) {
        if (dk_load->path != pl.e->path || dk_load->L != pl.L) return 0;   // one read at a time: this prompt does not wait for another's
    } else if (!dk_begin(pl, steer)) {
        return 0;
    }
    if (active() && now_ms() - dk_load->t0 < dk_load_ms) return 1;
    while (!dk_load->done.load() && now_ms() - dk_load->t0 < dk_load_ms) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    if (dk_load->done.load()) dk_commit();
    else fprintf(stderr, "[glimmer] disk cache: %s still being read after %.0f s: the prompt prefills\n", dk_load->path.c_str(), dk_load_ms / 1000.0);
    return 0;
}
// the idle save and shutdown (nothing generates): every conversation with a whole copy. Idle ones that still lack a copy get
// one now, evicting in the one order: what they push out has its file already (or a write in the queue)
void Sessions::dk_persist() {
    if (!dk) return;
    dk_reap();
    std::vector<long long> lack;
    for (auto& c : convs_) {
        dk_enqueue(*c, true);
        if (c->slot >= 0 && !c->busy && !c->left && !dk_whole(*c)) lack.push_back(c->id);
    }
    for (long long id : lack) for (size_t i = 0; i < convs_.size(); i++) if (convs_[i]->id == id) {   // (making room may drop others)
        Conv& c = *convs_[i];
        if (save_pages(c, 1 << 30, EVICT), keep(c, c.done)) dk_enqueue(c, true);
        break;
    }
}
// Everything that shapes a file's bytes: format, build (kernels and layouts change between builds), weights (path, every
// safetensors file's size and date), the drafter's too (a window holds its rings), card count, bytes of a unit. Files with anything else are refused.
std::string Sessions::dk_fingerprint(const DkFrom& from) const {
    std::ostringstream fp;
    fp << "glk1|build " << from.build;
    for (const std::string& model : {from.model, from.drafter}) {
        char rp[PATH_MAX];
        fp << "|" << (realpath(model.c_str(), rp) ? rp : model.c_str());
        std::vector<std::string> files;
        if (DIR* d = opendir(model.c_str())) {
            while (dirent* de = readdir(d)) {
                const std::string n = de->d_name;
                if (n.size() > 12 && n.compare(n.size() - 12, 12, ".safetensors") == 0) files.push_back(n);
            }
            closedir(d);
        }
        std::sort(files.begin(), files.end());
        for (auto& n : files) {
            struct stat st;
            if (stat((model + "/" + n).c_str(), &st) == 0) fp << "|" << n << ":" << st.st_size << ":" << st.st_mtime;
        }
    }
    fp << "|g" << e_.cards() << "|draft " << e_.can_draft() << "|" << Engine::PAGE_UNITS << "," << Engine::WIN_UNITS << "," << Engine::UNIT_B;
    if (e_.lora()) fp << "|lora " << e_.lora();              // other K and V (none: the name as before)
    return fp.str();
}
// a file passed its header: are its pieces exactly what this engine would copy? Pages from position 0 on, then windows, whole ones
bool Sessions::dk_fits(const kvd::Meta& m) {
    const size_t pages = (size_t)(m.kv_n + PAGE - 1) / PAGE * Engine::PAGE_UNITS, n = m.blobs.size();
    if (m.ng != 1 || m.kv_n < 1 || (int)m.toks.size() != m.kv_n || n <= pages || (n - pages) % Engine::WIN_UNITS) return false;
    for (size_t i = 0; i < n; i++) {
        const kvd::BlobMeta& b = m.blobs[i];
        const bool page = i < pages;
        const int unit = (int)(page ? i % Engine::PAGE_UNITS : (i - pages) % Engine::WIN_UNITS);
        if (b.size[0] != Engine::UNIT_B || b.pend != unit || (b.kind == kvd::KV_SEG) != page) return false;
        const int at = (int)(i / Engine::PAGE_UNITS) * PAGE;
        if (page ? b.a != at || b.b != std::min(at + PAGE, m.kv_n) : b.a < 1 || b.a > m.kv_n || (b.kind == kvd::END_STATE) != (b.a == m.kv_n) || b.a != m.blobs[i - unit].a) return false;
    }
    return true;
}
// At the end of the start. Never stops the start
void Sessions::dk_init(const DkFrom& from) {
    const char* dir = env_str("GLIMMER_DISK_CACHE");
    if (!dir || !*dir) return;
    auto off = [&](const std::string& why) {
        fprintf(stderr, "[glimmer] WARNING: disk cache off for this run: %s. Conversations do not survive a restart; everything else works as usual\n", why.c_str());
    };
    if (!host_.limit()) return off("it needs host memory for conversations (QE_KV_ARCHIVE_GB or GLIMMER_HOST_GB gave it 0)");
    dk_dir = dir;
    for (size_t i = 1; i <= dk_dir.size(); i++)               // (mkdir -p; an error shows at the lock file)
        if (i == dk_dir.size() || dk_dir[i] == '/') mkdir(dk_dir.substr(0, i).c_str(), 0755);
    dk_lock.fd = open((dk_dir + "/.glk.lock").c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
    if (dk_lock.fd < 0) return off(dk_dir + " is not writable: " + strerror(errno));
    if (flock(dk_lock.fd, LOCK_EX | LOCK_NB) != 0) return off(dk_dir + " is in use by another server");
    dk_budget = (uint64_t)(std::max(0.0, env_double("GLIMMER_DISK_CACHE_GB", 200.0)) * (1ull << 30));
    dk_reserve = (uint64_t)(std::max(0.0, env_double("GLIMMER_DISK_RESERVE_GB", 1.0)) * (1ull << 30));
    dk_min = std::max(1, env_int("GLIMMER_DISK_MIN_TOKENS", dk_min));
    dk_min_ms = env_double("GLIMMER_DISK_MIN_S", dk_min_ms / 1000.0) * 1000.0;
    dk_eager = env_int("GLIMMER_DISK_EAGER", 0) != 0;
    if (dk_eager) fprintf(stderr, "[glimmer] disk cache: eager (--disk-eager): every conversation is written after each reply once its host copy is whole\n");
    dk_load_ms = env_double("GLIMMER_DISK_LOAD_S", dk_load_ms / 1000.0) * 1000.0;
    dk_vectors = from.vectors;
    dk_fp = dk_fingerprint(from);
    int other = 0, bad = 0, unfit = 0;
    if (DIR* d = opendir(dk_dir.c_str())) {
        while (dirent* de = readdir(d)) {
            const std::string nm = de->d_name, path = dk_dir + "/" + nm;
            auto ends = [&](const char* x) { const size_t k = strlen(x); return nm.size() > k && nm.compare(nm.size() - k, k, x) == 0; };
            if (ends(".glk.part")) { unlink(path.c_str()); continue; }
            if (!ends(".glk")) continue;
            DkEnt en;
            en.path = path;
            const char* why = "";
            const kvd::Read v = kvd::read_header(path, dk_fp, en.m, &why);
            if (v == kvd::RD_NOT_OURS) continue;
            if (v == kvd::RD_BAD) {
                fprintf(stderr, "[glimmer] disk cache: refused and removed %s: %s\n", path.c_str(), why);
                unlink(path.c_str());
                bad++;
                continue;
            }
            struct stat st;
            if (stat(path.c_str(), &st) != 0) continue;
            en.bytes = (uint64_t)st.st_size;
            en.last_s = (double)st.st_mtime;
            en.own = v == kvd::RD_OK && (int)en.m.toks.size() <= context && dk_fits(en.m);
            if (v == kvd::RD_OTHER) other++;
            else if (!en.own) unfit++;
            if (!en.own) en.m = kvd::Meta{};
            dk_used += en.bytes;
            dk_idx.push_back(std::move(en));
        }
        closedir(d);
    }
    dk_room(0);
    dk_count();
#ifndef _WIN32  // [win] no SIGXFSZ
    std::signal(SIGXFSZ, SIG_IGN);                            // (a file size limit is a failed write, not the end of the server)
#endif
    try {
        dk = std::make_unique<kvd::Writer>();
    } catch (const std::exception& ex) {
        return off(ex.what());
    }
    fprintf(stderr, "[glimmer] disk cache %s: %d conversations, %.2f GB (budget %.0f GB); refused: %d of another build, model or layout (kept, removed when room is needed), "
                    "%d that do not fit this configuration, %d damaged (removed)\n", dk_dir.c_str(), dk_n.load(), dk_b.load() / 1e9, dk_budget / (double)(1ull << 30), other, unfit, bad);
}
