# План развития `keel::linalg`: полный функционал OpenBLAS и паритет/превосходство по производительности

Этот документ фиксирует архитектурный, алгоритмический и инженерный план доведения [`keel::linalg`](../include/keel/linalg.h) до **полного функционального охвата OpenBLAS (BLAS + LAPACK)** и **паритета / превосходства по производительности**. Актуальный операционный статус и чекбоксы задач ведутся в [`TODO.md`](../TODO.md).

---

## 1. Цели и ключевые архитектурные решения

- **Функциональный охват (Вариант А + классическая четвёрка):**
  - Типы данных: `keel::f32`, `keel::f64`, `keel::c32` (`Complex<f32>`), `keel::c64` (`Complex<f64>`).
  - Полный алгоритмический охват OpenBLAS в идиоматичном C++20 API `keel::linalg` (без C-интерфейсов `cblas_*` / `LAPACKE_*`):
    1. Полный **BLAS Level 1, 2, 3** (плотные, симметричные/эрмитовы, треугольные, ленточные `gb`/`sb`/`hb`/`tb` и упакованные `sp`/`hp`/`tp` матрицы, произвольные страйды `incx`/`incy`, поддержка `MatrixLayout::ColMajor` и `MatrixLayout::RowMajor`).
    2. Полный практический **LAPACK** (линейные решатели, оценки числа обусловленности `rcond`, обращения матриц, LU, Cholesky `Upper`/`Lower`, симметричный/эрмитов знаконеопределённый Bunch–Kaufman $LDL^T$ / $LDL^H$, ленточные и трёхдиагональные решатели, компактный блочный QR/LQ/RQ/QL, QR с пивотингом `geqp3`, МНК полного и неполного ранга `gels`/`gelsy`/`gelsd`, SVD с Divide-and-Conquer и Якоби, GSVD, симметричные/эрмитовы и несимметричные собственные значения, блочный Хессенберг, вещественный и комплексный Schur и QZ с упорядочиванием и Aggressive Early Deflation).
    3. Расширенный функционал поверх OpenBLAS (уровень `scipy.linalg` / MATLAB, приведённый ко всем 4 типам): `expm`, `logm`, `sqrtm`, `funm`, `expmv`, `sylvester` (включая чисто вещественный Bartels–Stewart), `lsqnonneg`, `rref`, инкрементальные апдейты `qr_update`, `qr_insert_col/row`, `qr_delete_col/row`, `cholesky_update`.
- **Стратегия производительности — «Single-Thread First, Threads Last»:**
  - Этапы 0–7 разрабатываются, профилируются и сдаются **строго в однопоточном режиме (`1T`)** против однопоточного `OpenBLAS` (`OPENBLAS_NUM_THREADS=1`).
  - Почему это критично (подтверждено замерами на референсной машине AMD Ryzen 9 5900X, Zen 3, AVX2+FMA):
    - 1 поток OpenBLAS выдаёт **62.8 GFLOPS** на `DGEMM` (~85% аппаратного пика ядра), тогда как текущий 24-поточный `keel::linalg` на `N=256` выдавал 48.9 GFLOPS (медленнее одного ядра OpenBLAS!), а на `N=64` в 1 потоке — всего 30.1 GFLOPS из-за спилла 20 YMM-регистров в стек и отсутствия prefetch/unroll.
    - На `QR`, `eig_sym`, `SVD` при `N=256` однопоточный OpenBLAS (`2.05 / 5.27 / 8.86 ms`) почти **вдвое быстрее** 24-поточного OpenBLAS (`3.58 / 8.17 / 11.56 ms`), потому что синхронизация потоков на средних панелях вредит.
    - В реальных пайплайнах (DSP, фильтрация, оптимизация, серверные батчи, WebAssembly) вызовы `linalg` часто уже идут из внешних рабочих потоков, где важна именно однопоточная эффективность без борьбы за общий пул.
  - Чтобы переход к **Этапу 8 (Многопоточность)** не потребовал переписывания ядер, во всех этапах 1–7 соблюдается правило **stateless-ядер**: никакого разделяемого глобального мутабельного состояния; буферы упаковки и рабочая память передаются явно через `keel::Allocator*` / `keel::ArenaTemp`.

---

## 2. Базовые замеры (Baseline)

Референсная машина: **AMD Ryzen 9 5900X (12C/24T, AVX2+FMA), Clang 21.1.8 `-O3 -DNDEBUG` vs OpenBLAS 0.3.34**.

| Операция | Размер $N$ | `keel` (текущий) | `OpenBLAS 1T` | `OpenBLAS MT` | Комментарий |
|---|---:|---:|---:|---:|---|
| **DGEMM** (`f64`) | 32 | 0.003 ms (25.9 GF/s) | 0.002 ms (33.8 GF/s) | 0.002 ms (33.9 GF/s) | `keel` 1T — оверхед упаковки |
| **DGEMM** (`f64`) | 64 | 0.017 ms (30.1 GF/s) | 0.010 ms (54.4 GF/s) | 0.010 ms (53.5 GF/s) | `keel` 1T — спилл 20 YMM |
| **DGEMM** (`f64`) | 128 | 0.095 ms (44.0 GF/s, MT) | 0.070 ms (59.9 GF/s) | 0.058 ms (72.5 GF/s) | Слишком ранний порог MT |
| **DGEMM** (`f64`) | 256 | 0.687 ms (48.9 GF/s, MT) | 0.534 ms (62.8 GF/s) | 0.904 ms (37.1 GF/s) | Дублирование упаковки `A` |
| **DGEMM** (`f64`) | 512 | 3.798 ms (70.7 GF/s, MT) | 4.277 ms (62.8 GF/s) | 2.190 ms (122.6 GF/s) | MT спасает, 1T слабее |
| **DGEMM** (`f64`) | 1024 | 14.39 ms (149.3 GF/s, MT) | 34.35 ms (62.5 GF/s) | 10.70 ms (200.6 GF/s) | ~75% от OpenBLAS MT |
| **ZGEMM** (`c64`) | 64 | 0.064 ms (32.9 GF/s) | 0.035 ms (60.5 GF/s) | 0.031 ms (67.3 GF/s) | Скалярный store + нет FMA |
| **ZGEMM** (`c64`) | 256 | 2.28 ms (58.8 GF/s, MT) | 2.01 ms (66.7 GF/s) | 0.89 ms (151.4 GF/s) | Выход на ~24 YMM spill |
| **ZGEMM** (`c64`) | 512 | 15.34 ms (70.0 GF/s, MT) | 15.77 ms (68.1 GF/s) | 4.90 ms (219.3 GF/s) | Просадка MT |
| **ZGEMM** (`c64`) | 1024 | 36.82 ms (233.3 GF/s, MT) | 129.28 ms (66.4 GF/s) | 28.27 ms (303.8 GF/s) | ~77% от OpenBLAS MT |
| **LU Solve** (`nrhs=1`) | 8 / 32 / 64 | 0.0003 / 0.002 / 0.012 ms | 0.002 / 0.010 / 0.018 ms | 0.002 / 0.010 / 0.028 ms | `keel` быстрее в 1.5–6× |
| **LU Solve** (`nrhs=1`) | 256 / 512 / 1024 | 1.15 / 5.09 / 24.36 ms | 0.36 / 2.17 / 14.95 ms | 0.50 / 2.33 / 14.28 ms | `trsm` + `gemm` тормозят |
| **Cholesky** (`f64`) | 64 / 256 / 512 / 1024 | 0.034 / 0.915 / 5.41 / 29.59 ms | 0.010 / 0.196 / 1.25 / 7.59 ms | 0.010 / 0.179 / 0.859 / 4.20 ms | Аллокации в `syrk`/`trsm` |
| **QR** (`f64`) | 64 / 128 / 256 | 0.16 / 1.38 / 11.25 ms | 0.07 / 0.41 / 2.05 ms | 0.13 / 0.68 / 3.58 ms | Неблокированный BLAS-2 |
| **eig_sym** (`f64`) | 64 / 128 / 256 | 0.32 / 2.88 / 35.97 ms | 0.29 / 1.15 / 5.27 ms | 0.38 / 1.84 / 8.17 ms | Скалярный `tred2` + `tql2` |
| **SVD** (`f64`) | 64 / 128 / 256 | 2.21 / 18.58 / 173.21 ms | 0.40 / 1.66 / 8.86 ms | 3.29 / 2.42 / 11.56 ms | Якоби вместо Bidiag + D&C |

---

## 3. Жёсткие инварианты экосистемы `keel` (обязательны на каждом этапе)

1. **Чистота заголовков:** в `include/keel/**` запрещены любые заголовки стандартной библиотеки C/C++ и ОС (`test_header_purity`, `test_guidelines_headers`).
2. **Типовая дисциплина `keel_enforce_guidelines`:** `BAN_RAW_INTS ALL`, `BAN_RAW_FLOATS ALL` во всех `.h` и `.cpp` (только `u8`, `u16`, `u32`, `u64`, `i8`, `i16`, `i32`, `i64`, `usize`, `isize`, `f32`, `f64`, `c32`, `c64` и `keel::as<T>(...)`). Разрешённый внешний префикс угловых скобок в приватных `.cpp` с Highway — только `<hwy/...>`.
3. **`noexcept` и `-fno-exceptions -fno-rtti`:** библиотека обязана собираться и проходить тесты при `-DKEEL_LINALG_NO_EXCEPTIONS_RTTI=ON` и при `-DKEEL_LINALG_WITH_HIGHWAY=OFF` (полный скалярный portable-путь).
4. **Память и аллокации:** в BLAS L1/L2/L3 запрещены прямые аллокации в куче на горячем пути (для малых размерностей — стек, для упаковки панелей BLAS-3 — переиспользуемый выровненный по 64 байта буфер арены/контекста; в LAPACK — `Allocator* alloc = nullptr` через `keel::get_scratch(alloc)`).
5. **100% обратная совместимость:** все существующие сигнатуры из `include/keel/linalg.h` продолжают работать без изменений для внешних потребителей (`keelcpp/control`, `keelcpp/stats`, `tests/test_linalg.cpp`).

---

## 4. Целевая модульная архитектура заголовков и исходников

- **`include/keel/linalg.h`** — зонтичный заголовок, включающий:
  - `include/keel/linalg/types.h` (`MatrixLayout`, `MatrixSide`, `MatrixUplo`, `MatrixTranspose`, `MatrixDiag`, `SvdJob`, `EigJob`, `ScalarTraits<T>`, `RealOf<T>`, `set_num_threads` / `get_num_threads`, `NnlsStats`)
  - `include/keel/linalg/blas1.h`
  - `include/keel/linalg/blas2.h`
  - `include/keel/linalg/blas3.h`
  - `include/keel/linalg/lapack_solve.h`
  - `include/keel/linalg/lapack_decomp.h`
  - `include/keel/linalg/lapack_eigen.h`
  - `include/keel/linalg/matfun.h`
- **Организация `src/`:** разделение по слоям (`blas1_*.cpp`, `blas2_*.cpp`, `blas3_*.cpp`, `trsm_syrk_*.cpp`, `lu.cpp`, `cholesky_ldl.cpp`, `band_tridiag.cpp`, `qr_lq.cpp`, `svd.cpp`, `eig_sym.cpp`, `eig_schur.cpp`, `qz.cpp`, `matrix_functions.cpp`, `special_solvers.cpp`, `factor_updates.cpp`) с общими шаблонными ядрами для четвёрки `f32`, `f64`, `c32`, `c64`.

---

## 5. Детальное описание этапов (Этап 0 — Этап 8)

### Этап 0. Инфраструктура, модульные заголовки, `1T`-переключатель, бенчмарк-стенд `bench_vs_openblas`
- **Цель этапа:** создать чистую модульную основу, зафиксировать однопоточный режим для Этапов 1–7 и автоматический стенд объективного сравнения с `OpenBLAS 1T` по скорости и точности.
- **Файлы и API:**
  - `include/keel/linalg/types.h`, `blas1.h`, `blas2.h`, `blas3.h`, `lapack_solve.h`, `lapack_decomp.h`, `lapack_eigen.h`, `matfun.h`, зонтичный `include/keel/linalg.h`.
  - Функции управления потоками `void set_num_threads(u32 n) noexcept;` и `u32 get_num_threads() noexcept;` (на время Этапов 0–7 по умолчанию `1`, в Этапе 8 — `0`/авто).
  - `benchmarks/bench_vs_openblas.cpp` и опция `KEEL_LINALG_BUILD_BENCHMARKS` в `CMakeLists.txt`.
- **Ключевые решения:**
  - `linalg_detail::parallel_for` при `get_num_threads() == 1` всегда идёт inline без касания `keel::ThreadPool`.
  - Разнесение `include/keel/linalg.h` на подзаголовки с сохранением всех текущих объявлений и проверкой через `test_header_purity` и `test_guidelines_headers`.
  - `bench_vs_openblas` через `keel::DynLib` в рантайме подхватывает системный или Python `libopenblas` / `libscipy_openblas64_` (с установкой `openblas_set_num_threads(1)`), замеряет GFLOPS/время и максимальную невязку по сетке размеров (`4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048`) для `f32, f64, c32, c64` и печатает таблицу `keel / OpenBLAS`.

### Этап 1. Полный BLAS Level 1 для `f32, f64, c32, c64` в 1 потоке
- **Цель этапа:** полное функциональное покрытие BLAS-1 и выход на полосу пропускания RAM.
- **Файлы и API:**
  - `include/keel/linalg/blas1.h`, `src/blas1_highway.cpp`, `src/blas1_portable.cpp`, `src/blas_common.cpp`.
  - Функции: `swap`, `copy`, `scal` (вкл. `c32*f32` и `c64*f64`), `axpy`, `axpby`, `dot`, `dsdot` / `sdsdot`, `dotu`, `dotc`, `nrm2`, `asum`, `iamax`, `iamin`, вращения Гивенса `rotg`, `rot`, модифицированные вращения `rotmg`, `rotm`.
- **Ключевые решения:**
  - Поддержка как быстрых перегрузок с единичным шагом, так и общих сигнатур с `isize incx, isize incy` (по правилам BLAS для отрицательных инкрементов).
  - 4 независимых векторных аккумулятора Highway на цикл для скрытия латентности FMA (4 такта на Zen 3).
  - Безветвевой SIMD `nrm2` с тремя масштабированными корзинками (Blue's / LAPACK `lassq` vectorization) для защиты от overflow/underflow без потери SIMD.

### Этап 2. Однопоточный `GEMM` (`f32, f64, c32, c64`, `ColMajor` + `RowMajor`) — паритет / победа над `OpenBLAS 1T`
- **Цель этапа:** закрыть отставание в однопоточном `GEMM` на всех размерах и добиться 100–115% от `OpenBLAS 1T` без единой аллокации на горячем пути.
- **Файлы и API:**
  - `include/keel/linalg/blas3.h`, `src/blas3_highway.cpp`, `src/blas3_portable.cpp`, `src/gemm_pack.h`.
  - Сигнатуры `gemm` с `MatrixLayout` (`ColMajor`/`RowMajor`) + сохранение текущих `ColMajor`-перегрузок.
- **Ключевые решения:**
  - **Безспилловая регистровая геометрия:**
    - На 16-регистровых таргетах (AVX2 / SSE4 / Wasm SIMD128): для `f64`/`f32` микроядро `2vec × 6` (12 аккумуляторов `C` + 2 вектора `A` + 2 ping-pong broadcast-регистра `B` = ровно 16 регистров); для `c64`/`c32` — `1vec × 6` или `2vec × 3` (12 аккумуляторов `Cr`/`Ci` + 2 `A` + 2 `B` = 16 регистров, 0 спиллов!).
    - На 32-регистровых таргетах (AVX-512 / ARM64 NEON / SVE): `4vec × 6` или `3vec × 8` (24 аккумулятора `C`).
  - Развёртка внутреннего цикла `kk` на 4, программный prefetch следующей колонки `C` и микропанелей `A_pack`/`B_pack`, настоящие `hn::MulAdd` / `hn::NegMulAdd` и векторная выгрузка `LoadInterleaved2` / `StoreInterleaved2` для комплексных матриц.
  - Упаковка панелей с транспонированием/сопряжением на лету (SIMD 4×4 / 8×8 in-register transpose для `Trans`/`ConjTrans`) в переиспользуемый выровненный буфер — **0 аллокаций `A_trans`/`B_trans`**.
  - Отдельные регистровые беспаковочные ядра для малых размерностей (`m, n, k <= 48..64`) и вытянутых матриц (`m <= 4` или `n <= 4`), а также бесплатная поддержка `RowMajor` через $C^T = \alpha B^T A^T + \beta C^T$.
  - Адаптивные параметры блокировки кэша `(mc, kc, nc)` с учётом размера элемента (`f32`, `f64`, `c32`, `c64`), чтобы `kc × nr` лежало в L1d (32 КБ), а `mc × kc` — в L2 (512 КБ).

### Этап 3. Полный BLAS Level 3 (`trsm`, `trmm`, `syrk`, `herk`, `syr2k`, `her2k`, `symm`, `hemm`, `gemmt`)
- **Цель этапа:** убрать аллокации и рекурсивные копирования из `trsm`/`syrk`, выйти на 85–95% скорости `GEMM` и закрыть весь стандартный BLAS-3.
- **Файлы и API:**
  - `include/keel/linalg/blas3.h`, `src/trsm_syrk_highway.cpp`, `src/trsm_syrk_portable.cpp`.
  - Функции для `f32, f64, c32, c64` (`ColMajor`/`RowMajor`): `trsm`, `trmm`, `syrk`, `herk`, `syr2k`, `her2k`, `symm`, `hemm`, `gemmt`.
- **Ключевые решения:**
  - Замена рекурсивных `trsm_generic` / `syrk_generic` (аллоцирующих `U01_T`, `V_T`, `V`) на настоящие блочные BLIS-алгоритмы:
    - `trsm`: упаковка диагональных треугольных блоков с предвычислением обратных диагоналей, решение микропанели на регистрах и обновление хвоста штатным микроядром `GEMM` (0 аллокаций).
    - `trmm`, `symm`, `hemm`: специализированные упаковщики треугольных/симметричных/эрмитовых панелей в общий пайплайн микроядра `GEMM`.
    - `syrk`, `herk`, `syr2k`, `her2k`, `gemmt`: вычисление только целевого треугольника (`Upper`/`Lower`) с микроядром на границе диагонали и полным микроядром `GEMM` на внедиагональных тайлах.

### Этап 4. Полный BLAS Level 2 (`f32, f64, c32, c64` — плотные, ленточные, packed)
- **Цель этапа:** полное покрытие BLAS-2 с кэш-тайлингом и Highway SIMD.
- **Файлы и API:**
  - `include/keel/linalg/blas2.h`, `src/blas2_highway.cpp`, `src/blas2_portable.cpp`.
  - Плотные: `gemv`, `symv`, `hemv`, `trmv`, `trsv`, `ger`, `geru`, `gerc`, `syr`, `her`, `syr2`, `her2`.
  - Ленточные: `gbmv`, `sbmv`, `hbmv`, `tbmv`, `tbsv`.
  - Packed-хранение: `spmv`, `hpmv`, `tpmv`, `tpsv`, `spr`, `hpr`, `spr2`, `hpr2`.
- **Ключевые решения:**
  - `gemv` (`NoTrans`/`Trans`/`ConjTrans`) с 4-колоночным/4-строчным слиянием в регистрах и L2-тайлингом.
  - `symv`/`hemv`: одновременный проход по строке и столбцу с двойным использованием каждого прочитанного элемента матрицы.
  - `trsv`: блочный треугольный векторизованный решатель.

### Этап 5. Линейные решатели и треугольные/ленточные факторизации (`f32, f64, c32, c64`)
- **Цель этапа:** обогнать или сравняться с `OpenBLAS 1T` в LU/Cholesky и закрыть весь набор прямых линейных решателей LAPACK.
- **Файлы и API:**
  - `include/keel/linalg/lapack_solve.h`, `src/lu.cpp`, `src/cholesky_ldl.cpp`, `src/band_tridiag.cpp`, `src/solve.cpp`.
- **Ключевые решения:**
  - **Cholesky (`Upper` и `Lower`):** регистровый/стековый fast-path для $N \le 64$ + блочный алгоритм (`nb = 64..128`) поверх новых `syrk`/`herk` и `trsm` с нулём аллокаций; `cholesky_solve` (`potrs`), `cholesky_inv` (`potri` = `trtri` + `lauum`), `cholesky_rcond` (`pocon` через оценку нормы Хагера–Хайэма `lacn2`), `cholesky_pivoted` (`pstrf`).
  - **LU:** блочный/рекурсивный `lu_factor` с кэш-дружественным блочным `laswp` (по полосам 32–64 столбцов), раздельный `lu_solve` (`getrs`), блочный `lu_inv` (`getri` через `trtri` + `trsm`/`gemm` без создания единичной матрицы $N \times N$), `lu_rcond` (`gecon`), оценка масштабирования `equilibrate` (`geequ`).
  - **Симметричные/эрмитовы знаконеопределённые матрицы:** блочный **Bunch–Kaufman** (`ldl_bunch_kaufman` / `sytrf`, `hetrf` с `lasyf`/`lahef` панелью + `GEMM`) + `ldl_bunch_kaufman_solve` / `inv` (существующий кроутовский `ldl_factor` сохраняется).
  - **Треугольные, трёхдиагональные и ленточные:** `tri_solve`, `tri_inv` (`trtri`), `tri_rcond` (`trcon`); трёхдиагональные `tridiag_solve` (`gtsv` с частичным пивотингом), `spd_tridiag_solve` (`ptsv` без пивотинга $LDL^T$); ленточные `band_lu_factor`/`band_lu_solve` (`gbtrf`/`gbtrs`) и `band_cholesky_factor`/`band_cholesky_solve` (`pbtrf`/`pbtrs`).

### Этап 6. Блочные ортогональные разложения `QR`/`LQ`/`RQ`/`QL`, `QRCP`, МНК `lstsq`
- **Цель этапа:** перевод всех ортогональных факторизаций и МНК на блочное WY-представление через `GEMM`/`TRMM`.
- **Файлы и API:**
  - `include/keel/linalg/lapack_decomp.h`, `src/qr_lq.cpp`, `src/factor_updates.cpp`.
- **Ключевые решения:**
  - Компактный интерфейс `(A, tau)` + блочный компактный WY-рефлектор (`larfg` SIMD + `larft` + `larfb` через `GEMM`/`TRMM`, `nb = 32..64`): `qr_factor`, `qr_multiply`, `qr_generate`; симметрично `lq_factor`, `lq_multiply`, `lq_generate`, а также `ql`/`rq`.
  - Блочный `qr_pivoted` по алгоритму `geqp3` (инкрементальное обновление норм столбцов + блочный сброс через `GEMM`).
  - Полный набор линейного МНК: `lstsq` (`gels` через компактный QR при $m \ge n$ и компактный LQ при $m < n$), рангово-устойчивые `lstsq_pivoted` (`gelsy` с полным ортогональным разложением `tzrzf`) и `lstsq_svd` (`gelsd`).
  - Перевод `qr_householder`, `la_solve(m > n)` и `qr_update` / `qr_insert_*` / `qr_delete_*` на новое быстрое ядро и расширение на все 4 типа.

### Этап 7. Спектральные разложения, Divide-and-Conquer `SVD` / `Eig`, `AED Schur/QZ` и матричные функции на 4 типах
- **Цель этапа:** ликвидировать отставание в 4–15× на `eig_sym`/`SVD`/спектре и довести матричные функции до полного покрытия 4 типов.
- **Файлы и API:**
  - `include/keel/linalg/lapack_eigen.h`, `include/keel/linalg/matfun.h`, `src/svd.cpp`, `src/eig_sym.cpp`, `src/eig_schur.cpp`, `src/qz.cpp`, `src/matrix_functions.cpp`, `src/special_solvers.cpp`.
- **Ключевые решения:**
  - **SVD:** поддержка `SvdJob` (`None`, `Thin`, `All`). Для $\min(m, n) \le 40$ — SIMD-Якоби; для $\min(m, n) > 40$ — QR/LQ-прекондиционирование при вытянутых матрицах ($\max(m,n) > 1.6 \min(m,n)$), блочная бидиагонализация Голуба–Кахана (`labrd` + `GEMM`) и **Divide-and-Conquer (`bdsdc` Gu–Eisenstat)** с решением векового уравнения и сборкой $U, V^T$ через `GEMM` (плюс быстрый `bdsqr` для `SvdJob::None`).
  - **Симметричный и эрмитов спектр (`eig_sym` / `eig_herm` для `f32, f64, c32, c64`):** блочная тридиагонализация (`latrd` + `syr2k`/`her2k` + `ormtr`/`unmtr`) + **Divide-and-Conquer (`stedc`)** для векторов, быстрый `sterf` для `EigJob::NoVec` и частичный спектр `eig_sym_select` (бисекция + обратная итерация по диапазону значений или индексов).
  - **Несимметричный спектр и обобщённые задачи:** блочная редукция Хессенберга (`lahr2` + `GEMM` + `orghr`/`unghr`), **Multi-Shift QR с Aggressive Early Deflation (AED, `laqr0`)** с блочным применением отражений 3×3 через малые `GEMM`, блочный `trevc3` (правые и левые собственные векторы через `GEMM`), полный драйвер `eig_general` (`geev`), вещественный обобщённый Шур `qz_real` (`gges` / `hgeqz` + `tgsen` + `tgevc`) и блочно-ускоренный комплексный `qz_complex`, обобщённый симметричный/эрмитов `eig_herm_generalized` (`sygvd`/`hegvd` типов 1, 2, 3).
  - **Матричные функции на всех 4 типах:** расширение `expm`, `logm`, `sqrtm`, `funm`, `expmv`, `sylvester` (включая нативный вещественный Bartels–Stewart на квазитреугольной вещественной форме Шура без конвертации в комплексные матрицы — ускорение в 3–4× для `f32`/`f64`) и `gsvd` на `f32, f64, c32, c64`.

### Этап 8. Финальный (при необходимости): многопоточность поверх готовых `1T`-ядер
- **Цель этапа:** активируется **только после закрытия всех однопоточных целей Этапов 1–7** для масштабирования на многоядерные CPU при больших размерах матриц.
- **Ключевые решения:**
  - 2D BLIS-параллелизм в `GEMM` / `SYRK` / `TRSM`: однократная параллельная упаковка общей панели `B_pack`, раздача независимых тайлов `(ic, jr)` по `keel::ThreadPool`, ограничение числа потоков числом физических ядер (чтобы избежать борьбы SMT-потоков за одни и те же FMA и L1d), точная калибровка порогов FLOPs (чтобы на $N \le 192$ не было просадок относительно `1T`).
  - Параллелизм по внешним полосам в крупных `BLAS-2` (вне L3) и независимым поддеревьям Divide-and-Conquer в `stedc` / `bdsdc`.

---

## 6. Протокол работы и передачи контекста между агентами

- **Как начинать сессию:**
  1. Прочитать [`TODO.md`](../TODO.md) и соответствующий раздел `docs/PLAN.md`.
  2. Убедиться, что текущая сборка и тесты проходят (`ctest --test-dir build --output-on-failure`), и при наличии стенда прогнать `bench_vs_openblas` в `1T`.
- **Как завершать этап / подэтап:**
  1. Прогнать стандартную сборку `Release` + `ctest --test-dir build --output-on-failure`.
  2. Проверить сборку и тесты при `-DKEEL_LINALG_NO_EXCEPTIONS_RTTI=ON` и при `-DKEEL_LINALG_WITH_HIGHWAY=OFF`.
  3. Прогнать `python3 tests/verify_reference.py` (дополняя его эталонными проверками NumPy/SciPy для новых функций).
  4. Прогнать `bench_vs_openblas` в `1T` (`OPENBLAS_NUM_THREADS=1`) и записать реальные цифры `keel 1T` vs `OpenBLAS 1T` в `TODO.md`.
  5. Обновить чекбоксы и секцию «Журнал передачи контекста (Handoff Log)» в [`TODO.md`](../TODO.md).
