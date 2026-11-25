# `GOVERNANCE.md` — Panduan Orkestrasi & Konsistensi Kode `vBPU Monera`
**Organisasi:** Nodus Ranvier Labs (`nodusranvierlabs`) — Whitecode Laboratories  
**Kepala Proyek & Orchestrator:** Yovan F. Maitlen  
**Tim Inti:** Yovan F. Maitlen, Joachim, Celine

---

## 1. Prinsip Orkestrasi: *Physics-First, Golden-Locked*

Pada proyek *Hardware–Software Co-Design* (`C++20 × CUDA × JAX × HLS`), inkonsistensi hampir selalu muncul dari 3 celah:
1. Rumus fisika berubah di Python/JAX tetapi tertinggal di `C++20`/CUDA.
2. Optimasi *low-level* merusak invarian fisika (`SE(3)`, `Zero-Telepathy = 0`, `BAR = 0`, atau `0 ULP`).
3. Perubahan bentuk tensor (*ABI drift*) memecahkan integrasi antar-anggota.

**Aturan Tunggal untuk Mencegahnya:**
> **Hanya ada satu sumber kebenaran fisika: `spec/` → `core/isa/` → `core/golden/`.**  
> Semua backend (`cpu`, `cuda`, `pallas`, `hls`) dan wrapper `JAX` wajib tunduk pada kontrak & *Golden Reference* tersebut dan diverifikasi otomatis oleh CI sebelum boleh di-merge ke `main`.

---

## 2. Pembagian Peran & Batas Kepemilikan Modul (`CODEOWNERS`)

Agar 3 orang bisa bergerak paralel **tanpa saling timpa file (*merge conflict*)**, kepemilikan dibagi secara ortogonal:

| Anggota | Peran Utama | Wilayah Kepemilikan Eksklusif | Tanggung Jawab Kunci |
|---|---|---|---|
| **Yovan F. Maitlen** | **Principal Investigator, Physics Owner & Chief Orchestrator** | `spec/`, `core/isa/`, `core/golden/`, merge ke `main` | • Memegang otoritas penuh seluruh keputusan fisika & invarian.<br>• Mengunci kontrak ABI (`descriptors.hpp`) & *Golden Reference*.<br>• Menulis prototipe inti + *architectural review* lintas modul. |
| **Joachim** *(Jalur A — Systems & Hardware Core)* | **C++20 / CUDA / HLS-Core Engineer** | `core/units/`, `backends/cpu/`, `backends/cuda/`, `CMakeLists.txt` | • Implementasi 5 unit `Bio-ISA` yang *HLS-clean* (nol heap, nol `pow`, nol `atomicAdd`).<br>• Optimasi SIMD/CUDA (`float4`, `II=1`) dengan target **0 ULP vs Golden**. |
| **Celine** *(Jalur B — JAX, Verification & Co-Design)* | **JAX FFI / Pallas / Audit & Benchmark Engineer** | `python/vbpu_monera/`, `backends/pallas/`, `tests/physics/`, `benchmarks/` | • Integrasi `jax.ffi` + `jax.custom_vjp` + `vmap` + backend Pallas TPU.<br>• Pemilik suite audit fisika (`SE(3)`, `FD-FP64`, `Zero-Telepathy`, `BAR`) & benchmark *Roofline* jujur vs `O(N^2)`. |

> **Catatan Fleksibilitas:** Jalur A dan Jalur B boleh ditukar antara Joachim dan Celine sesuai kekuatan masing-masing — yang wajib dijaga adalah **pemisahan dua jalur tersebut** agar titik temu mereka selalu lewat **1 kontrak terkunci (`core/isa/` + `tests/golden/`)** yang dipegang Yovan.

### Contoh Konfigurasi `.github/CODEOWNERS`
```text
# Kontrak Fisika, ISA, & Golden Oracle — WAJIB persetujuan Yovan
/spec/                  @yovan
/core/isa/              @yovan
/core/golden/           @yovan

# Jalur A — Core Units & Native Backends (review teknis Joachim + sign-off Yovan)
/core/units/            @joachim @yovan
/backends/cpu/          @joachim
/backends/cuda/         @joachim
/CMakeLists.txt         @joachim

# Jalur B — JAX API, Pallas TPU, Audit Fisika, & Benchmark (review Celine + sign-off Yovan)
/python/vbpu_monera/    @celine @yovan
/backends/pallas/       @celine
/tests/                 @celine @yovan
/benchmarks/            @celine
```

---

## 3. Alur Kerja Standar: *The 5-Step Co-Design Loop*

Setiap penambahan hukum fisika atau opcode baru (`FGU`, `SNCE`, `Bio-ALU`, `BAOAB`, `BAR`) **wajib** mengikuti urutan 5 langkah ini:

```text
[1. Physics RFC] ──► [2. Contract & Golden Lock] ──► [3A. Joachim: C++20/CUDA] ──┐
     (Yovan)                   (Yovan)               [3B. Celine: JAX + Audit] ──┼──► [4. CI 5 Gates] ──► [5. Merge]
                                                                                 │       (Otomatis)          (Yovan)
```

1. **Langkah 1 — *Physics Mini-RFC* (Yovan, maks 1 halaman di `spec/rfc/RFC-XXX.md`):**
   Menetapkan persamaan eksak, invarian wajib, kasus tepi (`r → 0`, `overflow`, `UNBOUND`), dan bentuk gradien VJP. *Tidak ada kode yang ditulis sebelum RFC disetujui Yovan.*
2. **Langkah 2 — *Contract & Golden Lock* (Yovan):**
   Yovan mengunci struct ABI di `core/isa/descriptors.hpp`, menulis implementasi referensi paling sederhana & jujur di `core/golden/`, dan membangkitkan vektor uji statis (*golden test vectors*). Setelah merge ke `main`, kontrak ini menjadi acuan tunggal.
3. **Langkah 3 — Eksekusi Paralel Tanpa Saling Tunggu (Joachim & Celine):**
   - **Joachim** mengerjakan `core/units/` + `backends/cpu/` + `backends/cuda/` hingga lulus `0 ULP` melawan `core/golden/`.
   - **Celine** secara paralel mengerjakan wrapper `python/vbpu_monera/` (`jax.ffi` + `custom_vjp`), `tests/physics/`, dan `benchmarks/` (bisa mulai lebih dulu menarget `core/golden/` sebelum kernel cepat Joachim selesai!).
4. **Langkah 4 — 5 Gerbang Otomatis CI (*Mechanical Enforcement*):**
   Pull Request **otomatis ditolak** jika salah satu gerbang gagal (lihat Bagian 4).
5. **Langkah 5 — *Orchestrator Sign-Off* & Merge (Yovan):**
   Karena kebenaran numerik dan *style* sudah disaring CI, review Yovan cukup fokus pada: **kebenaran fisika, kebersihan Bio-ISA, dan konsistensi lintas modul**.

---

## 4. Lima Gerbang Konsistensi Otomatis (CI Wajib Hijau)

Jangan mengandalkan pengecekan mata manusia untuk aturan yang bisa dicek mesin:

| Gerbang CI | Apa yang Dicek Otomatis | Syarat Lulus (Hard Gate) |
|---|---|---|
| **Gate 1: *HLS-Clean* Lint** | Pemindaian statis `core/units/` & `core/isa/` | 0 `malloc`/`new`, 0 `std::vector`, 0 `std::pow`, 0 `atomicAdd`, 0 rekursi, 0 `exception`. |
| **Gate 2: *Golden Parity*** | Bandingkan `CPU Strict` & `CUDA Strict` vs `core/golden/` | **0 ULP (`max_abs_err == 0.0`)** untuk mode strict; `< 1e-5` FP32 teraudit untuk Pallas TPU. |
| **Gate 3: Audit Fisika Mutlak** | `tests/physics/` pada tiap PR | `SE(3) < 1e-6`, `VJP vs FD-FP64 < 1e-5`, $C^2$ mulus di `r_cut`, `Zero-Telepathy == 0.0`, `BAR == 0.0`. |
| **Gate 4: ABI & Shape Safety** | Uji `vmap` batch `B > 1` + uji paksa kepadatan ekstrem | `overflow_flag > 0` wajib melempar `NeighborOverflowError` (nol *silent drop*). |
| **Gate 5: Higiene IP & Branding** | Regex/scan repositori | 0 kebocoran aset/bobot/dataset/branding privat **Nucleobase Labs / `OncoVac`** ke repo `vBPU-Monera`. |

---

## 5. Aturan Git, Branching, & Checklist Pull Request

- **Branch `main` selalu *protected*:** Tidak boleh *direct push* (termasuk oleh Orchestrator, kecuali *hotfix* darurat).
- **Konvensi Nama Branch:**
  - `rfc/<nama>` — spesifikasi fisika & ISA (Yovan)
  - `core/<unit>-<fitur>` — `C++20` / `CUDA` (Joachim)
  - `jax/<unit>-<fitur>` — `JAX FFI` / `Pallas` / `tests` (Celine)
  - `bench/<target>` — harness benchmark & *Roofline*
- **Aturan *Zero Duplication*:** Rumus fisika **tidak boleh** ditulis ulang di `backends/cpu/`, `backends/cuda/`, atau `python/`. Semua wajib memanggil `core/units/` (pengecualian tunggal: `backends/pallas/` untuk TPU yang wajib lulus Gate 2 & Gate 3).

### Template Wajib di Setiap Pull Request
```markdown
## Ringkasan Perubahan
- Mengacu pada RFC / Opcode: `RFC-XXX` / `<OPCODE>`
- Jalur: [ ] ISA/Golden (Yovan)  [ ] Core C++/CUDA (Joachim)  [ ] JAX/Audit/Bench (Celine)

## Checklist Konsistensi (Wajib Sebelum Minta Review)
- [ ] Tidak ada perubahan diam-diam pada persamaan fisika di luar `spec/`
- [ ] `core/units/` tetap 100% *HLS-clean* (nol heap, nol `std::pow`, nol `atomicAdd`)
- [ ] Lulus `tests/golden/` (cantumkan `max_abs_err` & `max_ulp`)
- [ ] Lulus `tests/physics/` (`SE(3)`, `VJP vs FD-FP64`, `Zero-Telepathy`, `C²`)
- [ ] Jika menyentuh performa: sertakan angka benchmark nyata (hardware, `N/M`, latensi, RAM/VRAM)
- [ ] Bebas aset/branding privat Nucleobase Labs
```

---

## 6. Ritme Sinkronisasi Tim (Ringan, Tanpa *Meeting Fatigue*)

| Jadwal | Durasi | Agenda Tetap | Output Konkret |
|---|---|---|---|
| **Senin (Sync Mingguan)** | 30 menit | Yovan menetapkan 1–2 target opcode/milestone minggu ini + mengunci perubahan ABI di `descriptors.hpp`. | Daftar issue mingguan & *contract freeze*. |
| **Selasa–Kamis (Async)** | 2 menit/hari | Update 3 baris di grup tim: *(1) Selesai, (2) Hari ini, (3) Blocker ABI/Fisika*. | Blocker fisika langsung diputuskan Yovan di hari yang sama. |
| **Jumat (Demo & Audit)** | 30 menit | Demo kode jalan nyata: status 5 Gerbang CI + hasil benchmark/profil terbaru (tanpa slide kosong). | Keputusan lanjut ke tahap berikutnya atau perbaikan numerik. |
