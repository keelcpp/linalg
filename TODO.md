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
- [x] Реализовать `MatrixLayout` (`ColMajor`, `RowMajor`) в API `gemm` (с сохранением всех старых сигнатур).
- [x] Спроектировать безспилловые микроядра Highway: `2vec × 6` (`f32`, `f64`) и безспилловые комплексные (`c32`, `c64`, интерливинг с отложенным `Reverse2`) на 16 регистрах (AVX2/SSE4/Wasm) + расширенные микроядра на 32 регистрах (AVX-512/NEON).
- [x] Добавить развёртку внутреннего цикла `kk` на 4, prefetch, настоящие `MulAdd`/`NegMulAdd` и `Store`/`StoreU` без скалярных краевых петель.
- [x] Заменить аллокации `A_trans`/`B_trans` на SIMD-упаковку с транспонированием/сопряжением на лету в 64B-выровненный буфер `keel::get_scratch(nullptr)`.
- [x] Настроить беспаковочный fast-path для малых матриц (`m, n, k <= 48..64`) и вытянутых матриц (`n == 1`, `m > 4 && n <= 4`).
- [x] Откалибровать `(mc, kc, nc)` под L1d/L2/L3 для `f32`, `f64`, `c32`, `c64` и добиться паритета / победы над `OpenBLAS 1T`.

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
| `dgemv` (`f64`) | 1024 | — | 0.085 ms (24.7 GF/s) | 0.121 ms (17.4 GF/s) | 70.4% |
| `SGEMM` (`f32`) | 8 / 32 / 64 | — | 14.6 / 94.3 / 118.8 GF/s | 30.8 / 131.4 / 142.2 GF/s | **211.1% / 139.4% / 119.7%** |
| `SGEMM` (`f32`) | 256 / 512 / 1024 | — | 138.6 / 138.9 / 140.8 GF/s | 131.1 / 135.7 / 133.2 GF/s | 94.5% / 97.7% / 94.6% |
| `DGEMM` (`f64`) | 8 / 32 / 64 | 30.1 GF/s (@64) | 13.5 / 46.7 / 56.8 GF/s | 29.1 / 66.6 / 52.6 GF/s | **215.3% / 142.6%** / 92.7% |
| `DGEMM` (`f64`) | 256 / 512 / 1024 | 48.9 / 149.3 GF/s (MT) | 64.0 / 63.6 / 64.3 GF/s | 66.3 / 67.5 / 67.7 GF/s | **103.6% / 106.1% / 105.4%** |
| `DGEMM (NT)` (`f64`) | 256 / 512 | — | 63.6 / 63.3 GF/s | 65.6 / 66.6 GF/s | **103.1% / 105.3%** |
| `CGEMM` (`c32`) | 8 / 32 / 64 | — | 39.7 / 107.7 / 123.6 GF/s | 56.7 / 135.4 / 118.1 GF/s | **142.7% / 125.7%** / 95.5% |
| `CGEMM` (`c32`) | 256 / 512 / 1024 | — | 137.1 / 140.0 / 143.0 GF/s | 138.9 / 142.0 / 141.3 GF/s | **101.3% / 101.4%** / 98.8% |
| `ZGEMM` (`c64`) | 8 / 32 / 64 | 32.9 GF/s (@64) | 26.9 / 57.2 / 63.6 GF/s | 33.5 / 68.1 / 63.4 GF/s | **124.4% / 119.1%** / 99.5% |
| `ZGEMM` (`c64`) | 256 / 512 / 1024 | 58.8 / 233.3 GF/s (MT) | 68.6 / 69.4 / 68.8 GF/s | 69.7 / 70.2 / 68.8 GF/s | **101.5% / 101.2% / 100.0%** |
| `ZGEMM (CN)` (`c64`) | 256 / 512 | — | 69.4 / 68.9 GF/s | 70.6 / 70.4 GF/s | **101.8% / 102.1%** |
| `dtrsm` (`f64`) | 256 / 1024 | — | 42.2 / 55.0 GF/s | 24.2 / 44.8 GF/s | 57.3% / 81.5% |
| `dsyrk` (`f64`) | 256 / 1024 | — | 61.7 / 65.7 GF/s | 19.1 / 29.1 GF/s | 31.0% / 44.3% |
| `LU Solve` (`nrhs=1`) | 64 / 256 / 1024 | 0.012 / 1.15 / — ms | 10.8 / 32.1 / 48.9 GF/s | 16.2 / 25.2 / 46.6 GF/s | **150.2%** / 78.7% / 95.4% |
| `Cholesky` (`f64`) | 256 / 1024 | 0.915 ms (@256) | 30.2 / 49.4 GF/s | 11.0 / 26.5 GF/s | 36.4% / 53.6% |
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
- **2026-11-29 (Этап 1 выполнен, коммит `ac648c7`):**
  - Реализован полный BLAS Level 1 для `f32, f64, c32, c64` (`swap`, `copy`, `scal`, `axpy`, `axpyc`, `axpby`, `dot`, `dsdot`, `sdsdot`, `dotc`, `dotu`, `nrm2`, `asum`, `sum`, `iamax`, `iamin`, `amax`, `amin`, `rotg`, `rot`, `rotmg`, `rotm`) с единичным и произвольным шагом (`incx`/`incy`, включая отрицательные).
  - Добавлены 4-аккумуляторные Highway SIMD ядра и безветвевой блочный `nrm2` (`src/blas1_highway.cpp`, `src/blas1_scalar.h`, `src/blas1_portable.cpp`, `src/blas_common.cpp`).
  - Дополнены `tests/test_linalg.cpp`, `tests/verify_reference.py` (27/27) и `benchmarks/bench_vs_openblas.cpp`. Проверены `Release`, `NO_EXCEPTIONS_RTTI=ON` и `WITH_HIGHWAY=OFF` (`ctest` 3/3 в каждой).
  - В `1T` на `N=4096` получены паритет или победа над OpenBLAS во всех ключевых операциях (`sdot` 103.2%, `ddot` 98.1%, `zdotc` 104.5%, `daxpy` 112.7%, `zaxpy` 100.9%, `daxpby` 113.2%, `drot` 120.9%, `snrm2` 370%, `dnrm2` 741.5%, `dznrm2` 543.3%, а на `N=1048576` — `dsdot` 146.3%, `idamax` 127.7%, `dnrm2` 469.2%).
- **2026-11-29 (Этап 2 выполнен):**
  - Расширены `include/keel/linalg/blas3.h`, `src/blas3_portable.cpp` и `src/blas3_highway.cpp`: `gemm` реализован для всех 4 типов (`f32, f64, c32, c64`) с поддержкой `MatrixLayout::ColMajor` и `MatrixLayout::RowMajor` и всех 9 комбинаций `(NoTrans, Trans, ConjTrans)`.
  - Убраны кучевые аллокации `A_trans`/`B_trans` (заменены на потоковую SIMD-упаковку с транспонированием/сопряжением на лету в 64B-буфер `keel::get_scratch(nullptr)`), убраны скалярные краевые циклы в микроядрах, добавлены развёртка `kk` на 4, `hwy::Prefetch` и беспаковочный fast-path для малых матриц (`2vec × 4`/`6` для real и `2vec × 3` с отложенным `Reverse2` для complex).
  - Комплексное микроядро `MicrokernelComplexInterleaved` (`2vec × 3` на 16 регистрах с чистыми `MulAdd` по `u`/`v` и `Reverse2` в эпилоге) дало 100% загрузку FMA без спиллов при сохранении побитовой эрмитовой симметрии для `A * A^H` и `A^H * A`.
  - Дополнены `tests/test_linalg.cpp`, `tests/verify_reference.py` (**31/31**), `benchmarks/bench_vs_openblas.cpp`. Все три сборки (`Release`, `NO_EXCEPTIONS_RTTI=ON`, `WITH_HIGHWAY=OFF`) прошли `ctest` **3/3**.
  - В `1T` против OpenBLAS: `dgemm` **103.6%–215.3%** (до `67.7 GF/s`), `dgemm(NT)` **103.1%–105.3%**, `zgemm` **99.5%–124.4%** (до `70.2 GF/s`), `zgemm(CN)` **101.8%–102.1%**, `cgemm` **95.5%–142.7%** (до `142.0 GF/s`), `sgemm` **88.9%–211.1%** (до `142.2 GF/s`). Следующий шаг — **Этап 3 (Полный BLAS Level 3)**.
