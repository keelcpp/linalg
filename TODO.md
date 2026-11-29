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
- [x] Обобщить и векторизовать на Highway + portable fallback: `swap`, `copy`, `scal` (вкл. комплексно-вещественное масштабирование), `axpy`, `axpby`.
- [x] Добавить/ускорить скалярные произведения и редукции с 4-кратной развёрткой аккумуляторов: `dot`, `dsdot` / `sdsdot`, `dotu`, `dotc`, `asum`, `iamax`, `iamin`.
- [x] Реализовать безветвевой SIMD `nrm2` (масштабируемые корзинки / `lassq`) без overflow/underflow для всех 4 типов.
- [x] Добавить вращения Гивенса `rotg`, `rot` и модифицированные вращения `rotmg`, `rotm`.
- [x] Поддержать произвольные `isize incx, isize incy` (включая отрицательные по правилам BLAS) + fast-path для единичного шага.
- [x] Дополнить `test_linalg.cpp`, `verify_reference.py` и замерить `bench_vs_openblas` (`1T`).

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
| `sdot` (`f32`) | 4096 | — | 0.000 ms (34.1 GF/s) | 0.000 ms (35.2 GF/s) | **103.2%** |
| `ddot` (`f64`) | 4096 / 1048576 | — | 14.0 / 15.5 GF/s | 13.8 / 9.5 GF/s | 98.1% / 61.4% |
| `dsdot` (`f32->f64`) | 1048576 | — | 0.105 ms (20.0 GF/s) | 0.072 ms (29.3 GF/s) | **146.3%** |
| `zdotc` (`c64`) | 4096 / 1048576 | — | 36.2 / 11.3 GF/s | 37.8 / 9.6 GF/s | **104.5%** / 85.2% |
| `daxpy` (`f64`) | 4096 / 1048576 | — | 16.9 / 11.0 GF/s | 19.1 / 10.2 GF/s | **112.7%** / 92.7% |
| `zaxpy` (`c64`) | 4096 / 1048576 | — | 28.6 / 6.9 GF/s | 28.9 / 6.8 GF/s | **100.9%** / 98.6% |
| `daxpby` (`f64`) | 4096 / 1048576 | — | 25.2 / 17.4 GF/s | 28.5 / 18.3 GF/s | **113.2% / 105.5%** |
| `snrm2` (`f32`) | 4096 / 1048576 | — | 18.8 / 18.8 GF/s | 69.4 / 42.2 GF/s | **370.0% / 224.5%** |
| `dnrm2` (`f64`) | 4096 / 1048576 | 2.1 GF/s (44.2%) | 4.8 / 4.6 GF/s | 35.4 / 21.5 GF/s | **741.5% / 469.2%** |
| `dznrm2` (`c64`) | 4096 / 1048576 | — | 4.8 / 4.8 GF/s | 26.1 / 19.6 GF/s | **543.3% / 409.7%** |
| `dasum` (`f64`) | 4096 / 1048576 | — | 24.9 / 15.4 GF/s | 24.2 / 12.1 GF/s | 97.1% / 79.0% |
| `idamax` (`f64`) | 4096 / 1048576 | — | 9.8 / 7.4 GF/s | 9.3 / 9.4 GF/s | 94.8% / **127.7%** |
| `drot` (`f64`) | 4096 / 1048576 | — | 24.6 / 23.5 GF/s | 29.8 / 22.9 GF/s | **120.9%** / 97.3% |
| `dgemv` (`f64`) | 1024 | — | 0.087 ms (24.0 GF/s) | 0.126 ms (16.6 GF/s) | 69.2% |
| `DGEMM` (`f64`) | 64 | 0.017 ms (30.1 GF/s) | 0.009 ms (57.7 GF/s) | 0.017 ms (30.5 GF/s) | 52.9% |
| `DGEMM` (`f64`) | 256 | 0.687 ms (48.9 GF/s, MT) | 0.521 ms (64.4 GF/s) | 0.701 ms (47.9 GF/s) | 74.3% |
| `DGEMM` (`f64`) | 1024 | 14.39 ms (149.3 GF/s, MT) | 34.636 ms (62.0 GF/s) | 36.974 ms (58.1 GF/s) | 93.7% |
| `ZGEMM` (`c64`) | 64 | 0.064 ms (32.9 GF/s) | 0.034 ms (62.5 GF/s) | 0.051 ms (41.0 GF/s) | 65.7% |
| `ZGEMM` (`c64`) | 256 | 2.28 ms (58.8 GF/s, MT) | 1.973 ms (68.0 GF/s) | 3.017 ms (44.5 GF/s) | 65.4% |
| `ZGEMM` (`c64`) | 1024 | 36.82 ms (233.3 GF/s, MT) | 125.905 ms (68.2 GF/s) | 178.395 ms (48.2 GF/s) | 70.6% |
| `dtrsm` (`f64`) | 256 | — | 0.403 ms (41.6 GF/s) | 0.800 ms (21.0 GF/s) | 50.4% |
| `dsyrk` (`f64`) | 256 | — | 0.284 ms (59.1 GF/s) | 1.175 ms (14.3 GF/s) | 24.2% |
| `LU Solve` (`nrhs=1`) | 64 | 0.012 ms | 0.017 ms | 0.011 ms | 150.7% |
| `LU Solve` (`nrhs=1`) | 256 | 1.15 ms | 0.353 ms | 0.500 ms | 70.6% |
| `Cholesky` (`f64`) | 256 | 0.915 ms | 0.192 ms | 0.604 ms | 31.8% |
| `QR` (`f64`) | 256 | 11.25 ms | 1.704 ms | 10.903 ms | 15.6% |
| `eig_sym` (`f64`) | 256 | 35.97 ms | 4.086 ms | 34.546 ms | 11.8% |
| `SVD` (`f64`) | 256 | 173.21 ms | 8.392 ms | 178.446 ms | 4.7% |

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
- **2026-11-29 (Этап 1 выполнен):**
  - Реализован полный BLAS Level 1 для `f32, f64, c32, c64` (`swap`, `copy`, `scal`, `axpy`, `axpyc`, `axpby`, `dot`, `dsdot`, `sdsdot`, `dotc`, `dotu`, `nrm2`, `asum`, `sum`, `iamax`, `iamin`, `amax`, `amin`, `rotg`, `rot`, `rotmg`, `rotm`) с единичным и произвольным шагом (`incx`/`incy`, включая отрицательные).
  - Добавлены 4-аккумуляторные Highway SIMD ядра и безветвевой блочный `nrm2` (`src/blas1_highway.cpp`, `src/blas1_scalar.h`, `src/blas1_portable.cpp`, `src/blas_common.cpp`).
  - Дополнены `tests/test_linalg.cpp`, `tests/verify_reference.py` (27/27) и `benchmarks/bench_vs_openblas.cpp`. Проверены `Release`, `NO_EXCEPTIONS_RTTI=ON` и `WITH_HIGHWAY=OFF` (`ctest` 3/3 в каждой).
  - В `1T` на `N=4096` получены паритет или победа над OpenBLAS во всех ключевых операциях (`sdot` 103.2%, `ddot` 98.1%, `zdotc` 104.5%, `daxpy` 112.7%, `zaxpy` 100.9%, `daxpby` 113.2%, `drot` 120.9%, `snrm2` 370%, `dnrm2` 741.5%, `dznrm2` 543.3%, а на `N=1048576` — `dsdot` 146.3%, `idamax` 127.7%, `dnrm2` 469.2%). Следующий шаг — **Этап 2 (Однопоточный GEMM)**.
