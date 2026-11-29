# TODO: Развитие `keel::linalg` (функционал OpenBLAS + производительность)

**Архитектурный план:** [`docs/PLAN.md`](docs/PLAN.md)  
**Активный режим:** Вариант А (идиоматичный C++20 API `keel::linalg`) | Типы: `f32, f64, c32, c64` | **Приоритет: 100% однопоток (`1T`) на Этапах 0–7, многопоточность — только Этап 8**.

---

## Инструкция для следующего агента

1. Перед началом работы прочитай этот файл и нужный раздел [`docs/PLAN.md`](docs/PLAN.md) — не меняй архитектуру и стратегию «Single-Thread First» без согласования с пользователем.
2. Соблюдай инварианты `keel`:
   - Запрещены STL/CRT-заголовки в `include/keel/**` (`test_header_purity`, `test_guidelines_headers`).
   - Во всех файлах действуют `BAN_RAW_INTS ALL` и `BAN_RAW_FLOATS ALL` (`keel::u8..u64`, `i8..i64`, `usize`, `isize`, `f32`, `f64`, `c32`, `c64`, `as<T>`).
   - Всё обязано собираться в `-DKEEL_LINALG_NO_EXCEPTIONS_RTTI=ON` и `-DKEEL_LINALG_WITH_HIGHWAY=OFF`.
   - В BLAS L1/L2/L3 — никаких прямых аллокаций в куче на горячем пути; все ядра должны оставаться stateless ради Этапа 8.
3. Проверяй каждый завершённый подэтап командами:
   - `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j && ctest --test-dir build --output-on-failure`
   - Сборки `-DKEEL_LINALG_NO_EXCEPTIONS_RTTI=ON` и `-DKEEL_LINALG_WITH_HIGHWAY=OFF`
   - `python3 tests/verify_reference.py build/test_linalg`
4. Начиная с Этапа 0, гоняй `bench_vs_openblas` с `OPENBLAS_NUM_THREADS=1` и заноси замеренные числа в таблицу ниже.
5. По завершении работы отметь выполненные пункты `[x]` и добавь запись в «Журнал этапов (Handoff Log)» в конце файла.

---

## Этап 0. Инфраструктура, модульные заголовки и стенд `bench_vs_openblas`
- [x] Ввести `set_num_threads(u32)` / `get_num_threads()` и перевести `linalg_detail::parallel_for` на inline-путь при `get_num_threads() == 1` (временно default = `1` на Этапы 0–7, либо явный 1T-контроль).
- [x] Выделить модульные подзаголовки в `include/keel/linalg/`: `types.h`, `blas1.h`, `blas2.h`, `blas3.h`, `lapack_solve.h`, `lapack_decomp.h`, `lapack_eigen.h`, `matfun.h`; оставить `include/keel/linalg.h` зонтичным.
- [x] Проверить `test_header_purity` и `test_guidelines_headers` на всех новых подзаголовках.
- [x] Добавить `KEEL_LINALG_BUILD_BENCHMARKS` и `benchmarks/bench_vs_openblas.cpp` с загрузкой `libopenblas` / `libscipy_openblas-*.so` через `keel::DynLib` (`openblas_set_num_threads(1)`), проверкой невязки и сводной таблицей `keel 1T / OpenBLAS 1T`.

## Этап 1. Полный BLAS Level 1 (`f32, f64, c32, c64`, `1T`)
- [ ] Обобщить и векторизовать на Highway + portable fallback: `swap`, `copy`, `scal` (вкл. комплексно-вещественное масштабирование), `axpy`, `axpby`.
- [ ] Добавить/ускорить скалярные произведения и редукции с 4-кратной развёрткой аккумуляторов: `dot`, `dsdot` / `sdsdot`, `dotu`, `dotc`, `asum`, `iamax`, `iamin`.
- [ ] Реализовать безветвевой SIMD `nrm2` (масштабируемые корзинки / `lassq`) без overflow/underflow для всех 4 типов.
- [ ] Добавить вращения Гивенса `rotg`, `rot` и модифицированные вращения `rotmg`, `rotm`.
- [ ] Поддержать произвольные `isize incx, isize incy` (включая отрицательные по правилам BLAS) + fast-path для единичного шага.
- [ ] Дополнить `test_linalg.cpp`, `verify_reference.py` и замерить `bench_vs_openblas` (`1T`).

## Этап 2. Однопоточный `GEMM` (`f32, f64, c32, c64`, `ColMajor` + `RowMajor`)
- [ ] Реализовать `MatrixLayout` (`ColMajor`, `RowMajor`) в API `gemm` (с сохранением всех старых сигнатур).
- [ ] Спроектировать безспилловые микроядра Highway: `2vec × 6` (`f32`, `f64`) и безспилловые комплексные (`c32`, `c64`) на 16 регистрах (AVX2/SSE4/Wasm) + расширенные микроядра на 32 регистрах (AVX-512/NEON).
- [ ] Добавить развёртку внутреннего цикла `kk` на 4, prefetch, настоящие `MulAdd`/`NegMulAdd` и `LoadInterleaved2`/`StoreInterleaved2` в комплексном ядре.
- [ ] Заменить аллокации `A_trans`/`B_trans` на SIMD-упаковку с транспонированием/сопряжением на лету в переиспользуемый выровненный буфер арены/контекста.
- [ ] Настроить беспаковочный fast-path для малых матриц (`m, n, k <= 48..64`) и вытянутых матриц (`m <= 4` или `n <= 4`).
- [ ] Откалибровать `(mc, kc, nc)` под L1d/L2/L3 для `f32`, `f64`, `c32`, `c64` и добиться `>= 100%` скорости `OpenBLAS 1T`.

## Этап 3. Полный BLAS Level 3 (`f32, f64, c32, c64`, `1T`)
- [ ] Переписать `trsm` на блочный BLIS-пайплайн с инвертированным диагональным блоком и `GEMM`-микроядром (0 аллокаций).
- [ ] Реализовать `trmm` поверх `GEMM`-пайплайна с треугольной упаковкой.
- [ ] Реализовать `syrk`, `herk`, `syr2k`, `her2k`, `gemmt` (обновление только целевого треугольника без копирования всей матрицы).
- [ ] Реализовать `symm`, `hemm` с симметричной/эрмитовой упаковкой панелей.
- [ ] Проверить точность и скорость против `OpenBLAS 1T` во всех режимах `Side`/`Uplo`/`Trans`/`Diag`.

## Этап 4. Полный BLAS Level 2 (`f32, f64, c32, c64`, `1T`)
- [ ] Ускорить плотные операции (Highway + L2-тайлинг): `gemv` (4-колоночное/4-строчное слияние, `NoTrans`/`Trans`/`ConjTrans`), `symv`, `hemv`, `trmv`, `trsv`, `ger`, `geru`, `gerc`, `syr`, `her`, `syr2`, `her2`.
- [ ] Добавить ленточные матрицы: `gbmv`, `sbmv`, `hbmv`, `tbmv`, `tbsv`.
- [ ] Добавить упакованные (packed) матрицы: `spmv`, `hpmv`, `tpmv`, `tpsv`, `spr`, `hpr`, `spr2`, `hpr2`.
- [ ] Покрыть тестами, `verify_reference.py` и замерами `bench_vs_openblas` (`1T`).

## Этап 5. Линейные решатели и треугольные/ленточные факторизации (`f32, f64, c32, c64`, `1T`)
- [ ] **Cholesky (`Upper`/`Lower`):** fast-path для `N <= 64` + блочный алгоритм на новых `syrk`/`herk` и `trsm`; добавить `cholesky_solve` (`potrs`), `cholesky_inv` (`potri`), `cholesky_rcond` (`pocon`), `cholesky_pivoted` (`pstrf`).
- [ ] **LU:** кэш-дружественный блочный `laswp` + `lu_factor` на все 4 типа; добавить `lu_solve` (`getrs`), блочный `lu_inv` (`getri` через `trtri` + `trsm`/`gemm`), `lu_rcond` (`gecon`), `equilibrate` (`geequ`).
- [ ] **Bunch–Kaufman:** реализовать блочный `ldl_bunch_kaufman` (`sytrf`/`hetrf`) + `ldl_bunch_kaufman_solve` / `inv` (сохранив существующий `ldl_factor`).
- [ ] **Треугольные, трёхдиагональные и ленточные:** `tri_solve`, `tri_inv` (`trtri`), `tri_rcond` (`trcon`), `tridiag_solve` (`gtsv`), `spd_tridiag_solve` (`ptsv`), `band_lu_factor`/`solve` (`gbtrf`/`gbtrs`), `band_cholesky_factor`/`solve` (`pbtrf`/`pbtrs`).

## Этап 6. Блочные ортогональные разложения `QR`/`LQ`/`RQ`/`QL`, `QRCP`, МНК (`f32, f64, c32, c64`, `1T`)
- [ ] Реализовать компактный WY-механизм (`larfg` SIMD, `larft`, `larfb` через `GEMM`/`TRMM`) и перевести `qr_householder` и `la_solve(m > n)` на блочный путь.
- [ ] Добавить компактные факторизации и применение/генерацию `Q`: `qr_factor`/`qr_multiply`/`qr_generate`, `lq_*`, `ql_*`, `rq_*`.
- [ ] Переписать `qr_pivoted` на блочный алгоритм `geqp3` с инкрементальным обновлением норм.
- [ ] Реализовать линейный МНК для 4 типов: `lstsq` (`gels`), `lstsq_pivoted` (`gelsy` + `tzrzf`), `lstsq_svd` (`gelsd`).
- [ ] Обобщить `qr_update`, `qr_insert_col/row`, `qr_delete_col/row` на все 4 типа.

## Этап 7. Спектральные разложения, Divide-and-Conquer `SVD`/`Eig`, `AED Schur/QZ` и матричные функции (`f32, f64, c32, c64`, `1T`)
- [ ] **SVD:** добавить `SvdJob` (`None`/`Thin`/`All`), QR/LQ-сжатие для вытянутых матриц, блочную бидиагонализацию (`labrd` + `GEMM`), Divide-and-Conquer (`bdsdc`) и быстрый `bdsqr` для `SvdJob::None` (Якоби оставить для `min(m,n) <= 40`).
- [ ] **Симметричный/эрмитов спектр (`eig_sym` / `eig_herm` на 4 типах):** блочная тридиагонализация (`latrd` + `syr2k`/`her2k`) + `stedc` (Divide-and-Conquer) + `sterf` (`EigJob::NoVec`) + частичный спектр `eig_sym_select`.
- [ ] **Несимметричный спектр, Schur и QZ:** блочный Хессенберг (`lahr2` + `GEMM`), Multi-Shift QR с Aggressive Early Deflation (`laqr0`), блочный `trevc3`, полный драйвер `eig_general` (`geev`), вещественный `qz_real` (`gges`/`hgeqz`/`tgsen`/`tgevc`), ускоренный `qz_complex`, обобщённый `eig_herm_generalized` (`sygvd`/`hegvd` типов 1/2/3).
- [ ] **Матричные функции на 4 типах:** расширить `expm`, `logm`, `sqrtm`, `funm`, `expmv`, `sylvester` (вкл. нативный вещественный Bartels–Stewart) и `gsvd` на `f32, f64, c32, c64`.

## Этап 8. Финальный (при необходимости): многопоточность поверх готовых `1T`-ядер
- [ ] Вернуть `get_num_threads()` к авто-настройке по физическим ядрам; реализовать `set_num_threads`.
- [ ] Внедрить 2D BLIS-параллелизм в `GEMM`/`SYRK`/`TRSM` (однократная параллельная упаковка `B_pack`, распределение `(ic, jr)`, кап по физическим ядрам, калибровка порогов FLOPs).
- [ ] Добавить параллелизм в крупные `BLAS-2` и поддеревья Divide-and-Conquer (`stedc`, `bdsdc`).
- [ ] Провести финальное сравнение `keel MT` vs `OpenBLAS MT` на сетке размеров.

---

## Сводка замеров производительности (`1T`, Ryzen 9 5900X)

| Операция | Размер $N$ | Baseline `keel` | `OpenBLAS 1T` | Текущий `keel 1T` | Отношение к `OpenBLAS 1T` |
|---|---:|---:|---:|---:|---:|
| `ddot` (`f64`) | 1048576 | — | 0.127 ms (16.5 GF/s) | 0.182 ms (11.6 GF/s) | 70.1% |
| `daxpy` (`f64`) | 1048576 | — | 0.176 ms (11.9 GF/s) | 0.159 ms (13.2 GF/s) | 110.4% |
| `dnrm2` (`f64`) | 1048576 | — | 0.440 ms (4.8 GF/s) | 0.996 ms (2.1 GF/s) | 44.2% |
| `dgemv` (`f64`) | 1024 | — | 0.085 ms (24.7 GF/s) | 0.108 ms (19.4 GF/s) | 78.8% |
| `DGEMM` (`f64`) | 64 | 0.017 ms (30.1 GF/s) | 0.009 ms (57.8 GF/s) | 0.017 ms (30.8 GF/s) | 53.2% |
| `DGEMM` (`f64`) | 256 | 0.687 ms (48.9 GF/s, MT) | 0.519 ms (64.7 GF/s) | 0.695 ms (48.3 GF/s) | 74.6% |
| `DGEMM` (`f64`) | 1024 | 14.39 ms (149.3 GF/s, MT) | 34.537 ms (62.2 GF/s) | 35.055 ms (61.3 GF/s) | 98.5% |
| `ZGEMM` (`c64`) | 64 | 0.064 ms (32.9 GF/s) | 0.034 ms (62.5 GF/s) | 0.051 ms (41.4 GF/s) | 66.3% |
| `ZGEMM` (`c64`) | 256 | 2.28 ms (58.8 GF/s, MT) | 1.967 ms (68.2 GF/s) | 3.040 ms (44.1 GF/s) | 64.7% |
| `ZGEMM` (`c64`) | 1024 | 36.82 ms (233.3 GF/s, MT) | 126.123 ms (68.1 GF/s) | 177.385 ms (48.4 GF/s) | 71.1% |
| `dtrsm` (`f64`) | 256 | — | 0.390 ms (43.0 GF/s) | 0.801 ms (21.0 GF/s) | 48.8% |
| `dsyrk` (`f64`) | 256 | — | 0.277 ms (60.5 GF/s) | 1.178 ms (14.2 GF/s) | 23.5% |
| `LU Solve` (`nrhs=1`) | 64 | 0.012 ms | 0.017 ms | 0.011 ms | 146.0% |
| `LU Solve` (`nrhs=1`) | 256 | 1.15 ms | 0.351 ms | 0.505 ms | 69.5% |
| `Cholesky` (`f64`) | 256 | 0.915 ms | 0.189 ms | 0.608 ms | 31.1% |
| `QR` (`f64`) | 256 | 11.25 ms | 1.750 ms | 10.906 ms | 16.0% |
| `eig_sym` (`f64`) | 256 | 35.97 ms | 4.129 ms | 34.585 ms | 11.9% |
| `SVD` (`f64`) | 256 | 173.21 ms | 8.444 ms | 179.566 ms | 4.7% |

---

## Журнал этапов (Handoff Log)

- **2026-11-29 (Старт / Фиксация плана):**
  - Проведено сравнение `keel::linalg` и `OpenBLAS 0.3.34` (как в MT, так и в `OPENBLAS_NUM_THREADS=1`) на AMD Ryzen 9 5900X.
  - Зафиксирован вектор развития: **Вариант А** (`keel::linalg` C++20 API), **классическая четвёрка типов (`f32, f64, c32, c64`)**, **сначала `1T`-ускорения (Этапы 0–7), многопоточность — в самом конце (Этап 8)**.
  - Созданы [`docs/PLAN.md`](docs/PLAN.md) и [`TODO.md`](TODO.md). Следующий шаг — **Этап 0**.
- **2026-11-29 (Этап 0 выполнен):**
  - Заголовок `include/keel/linalg.h` разнесён на 8 модульных подзаголовков в `include/keel/linalg/` (`types.h`, `blas1.h`, `blas2.h`, `blas3.h`, `lapack_solve.h`, `lapack_decomp.h`, `lapack_eigen.h`, `matfun.h`); `cmake/CheckHeaderPurity.cmake` обновлён на рекурсивную проверку (все 9 публичных заголовков).
  - Добавлены `MatrixLayout`, `SvdJob`, `EigJob`, `ScalarTraits<T>`, `LinalgScalar`, `RealOf<T>`, а также `set_num_threads(u32)` / `get_num_threads()` (по умолчанию `1u` для Этапов 0–7) с inline-исполнением `linalg_detail::parallel_for` при `1T` (`src/linalg_internal.h`, `src/blas_common.cpp`, `src/blas3_portable.cpp`).
  - Добавлены `KEEL_LINALG_BUILD_BENCHMARKS` и стенд `benchmarks/bench_vs_openblas.cpp` (динамическая загрузка `libopenblas` / `libscipy_openblas-*.so` через `keel::DynLib`, сравнение `keel 1T` vs `OpenBLAS 1T` с контролем невязки).
  - Проверены сборки `Release`, `-DKEEL_LINALG_NO_EXCEPTIONS_RTTI=ON` и `-DKEEL_LINALG_WITH_HIGHWAY=OFF` (`ctest` 3/3 в каждой, `verify_reference.py` 23/23). Следующий шаг — **Этап 1 (Полный BLAS Level 1)**.
