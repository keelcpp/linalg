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
- [x] Переписать `trsm` на блочный BLIS-пайплайн с инвертированным диагональным блоком и `GEMM`-микроядром (0 аллокаций).
- [x] Реализовать `trmm` поверх `GEMM`-пайплайна с треугольной упаковкой.
- [x] Реализовать `syrk`, `herk`, `syr2k`, `her2k`, `gemmt` (обновление только целевого треугольника без копирования всей матрицы).
- [x] Реализовать `symm`, `hemm` с симметричной/эрмитовой упаковкой панелей.
- [x] Проверить точность и скорость против `OpenBLAS 1T` во всех режимах `Side`/`Uplo`/`Trans`/`Diag`.

## Этап 4. Полный BLAS Level 2 (`f32, f64, c32, c64`, `1T`)
- [x] Ускорить плотные операции (Highway + L2-тайлинг): `gemv` (4-колоночное/4-строчное слияние, `NoTrans`/`Trans`/`ConjTrans`), `symv`, `hemv`, `trmv`, `trsv`, `ger`, `geru`, `gerc`, `syr`, `her`, `syr2`, `her2`.
- [x] Добавить ленточные матрицы: `gbmv`, `sbmv`, `hbmv`, `tbmv`, `tbsv`.
- [x] Добавить упакованные (packed) матрицы: `spmv`, `hpmv`, `tpmv`, `tpsv`, `spr`, `hpr`, `spr2`, `hpr2`.
- [x] Покрыть тестами, `verify_reference.py` и замерами `bench_vs_openblas` (`1T`).

## Этап 5. Линейные решатели и треугольные/ленточные факторизации (`f32, f64, c32, c64`, `1T`)
- [x] **Cholesky (`Upper`/`Lower`):** fast-path для `N <= 64` + блочный алгоритм на новых `syrk`/`herk` и `trsm`; добавить `cholesky_solve` (`potrs`), `cholesky_inv` (`potri`), `cholesky_rcond` (`pocon`), `cholesky_pivoted` (`pstrf`).
- [x] **LU:** кэш-дружественный блочный `laswp` + `lu_factor` на все 4 типа; добавить `lu_solve` (`getrs`), блочный `lu_inv` (`getri` через `trtri` + `trsm`/`gemm`), `lu_rcond` (`gecon`), `equilibrate` (`geequ`).
- [x] **Bunch–Kaufman:** реализовать блочный `ldl_bunch_kaufman` (`sytrf`/`hetrf`) + `ldl_bunch_kaufman_solve` / `inv` (сохранив существующий `ldl_factor`).
- [x] **Треугольные, трёхдиагональные и ленточные:** `tri_solve`, `tri_inv` (`trtri`), `tri_rcond` (`trcon`), `tridiag_solve` (`gtsv`), `spd_tridiag_solve` (`ptsv`), `band_lu_factor`/`solve` (`gbtrf`/`gbtrs`), `band_cholesky_factor`/`solve` (`pbtrf`/`pbtrs`).

## Этап 6. Блочные ортогональные разложения `QR`/`LQ`/`RQ`/`QL`, `QRCP`, МНК (`f32, f64, c32, c64`, `1T`)
- [x] Реализовать компактный WY-механизм (`larfg` SIMD, `larft`, `larfb` через `GEMM`/`TRMM`) и перевести `qr_householder` и `la_solve(m > n)` на блочный путь.
- [x] Добавить компактные факторизации и применение/генерацию `Q`: `qr_factor`/`qr_multiply`/`qr_generate`, `lq_*`, `ql_*`, `rq_*`.
- [x] Переписать `qr_pivoted` на блочный алгоритм `geqp3` с инкрементальным обновлением норм.
- [x] Реализовать линейный МНК для 4 типов: `lstsq` (`gels`), `lstsq_pivoted` (`gelsy` + `tzrzf`), `lstsq_svd` (`gelsd`).
- [x] Обобщить `qr_update`, `qr_insert_col/row`, `qr_delete_col/row` на все 4 типа.

## Этап 7. Спектральные разложения, Divide-and-Conquer `SVD`/`Eig`, `AED Schur/QZ` и матричные функции (`f32, f64, c32, c64`, `1T`)
- [x] **SVD:** добавить `SvdJob` (`None`/`Thin`/`All`), QR/LQ-сжатие для вытянутых матриц, блочную бидиагонализацию (`labrd` + `GEMM`), Divide-and-Conquer (`bdsdc`) и быстрый `bdsqr` для `SvdJob::None` (Якоби оставить для `min(m,n) <= 40`).
- [x] **Симметричный/эрмитов спектр (`eig_sym` / `eig_herm` на 4 типах):** блочная тридиагонализация (`latrd` + `syr2k`/`her2k`) + `stedc` (Divide-and-Conquer) + `sterf` (`EigJob::NoVec`) + частичный спектр `eig_sym_select`.
- [x] **Несимметричный спектр, Schur и QZ:** блочный Хессенберг (`lahr2` + `GEMM`), Multi-Shift QR с Aggressive Early Deflation (`laqr0`), блочный `trevc3`, полный драйвер `eig_general` (`geev`), вещественный `qz_real` (`gges`/`hgeqz`/`tgsen`/`tgevc`), ускоренный `qz_complex`, обобщённый `eig_herm_generalized` (`sygvd`/`hegvd` типов 1/2/3).
- [x] **Матричные функции на 4 типах:** расширить `expm`, `logm`, `sqrtm`, `funm`, `expmv`, `sylvester` (вкл. нативный вещественный Bartels–Stewart) и `gsvd` на `f32, f64, c32, c64`.

## Этап 8. Финальный (при необходимости): многопоточность поверх готовых `1T`-ядер
- [x] Вернуть `get_num_threads()` к авто-настройке по физическим ядрам; реализовать `set_num_threads`.
- [x] Внедрить 2D BLIS-параллелизм в `GEMM`/`SYRK`/`TRSM` (однократная параллельная упаковка `B_pack`, распределение `(ic, jr)`, кап по физическим ядрам, калибровка порогов FLOPs).
- [x] Добавить параллелизм в крупные `BLAS-2` и поддеревья Divide-and-Conquer (`stedc`, `bdsdc`).
- [x] Провести финальное сравнение `keel MT` vs `OpenBLAS MT` на сетке размеров.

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
| `sgemv` (`f32`) | 64 / 256 / 1024 | — | 60.8 / 61.6 / 50.9 GF/s | 60.0 / 58.6 / 46.3 GF/s | 98.6% / 95.0% / 90.9% |
| `dgemv` (`f64`) | 64 / 256 / 1024 | — | 34.1 / 25.2 / 23.6 GF/s | 44.2 / 28.6 / 22.3 GF/s | **129.7% / 113.6%** / 94.7% |
| `dgemv(T)` (`f64`) | 64 / 256 / 1024 | — | 32.5 / 28.5 / 25.0 GF/s | 37.5 / 30.2 / 25.2 GF/s | **115.3% / 106.0% / 101.0%** |
| `zgemv` (`c64`) | 64 / 256 / 1024 | — | 48.8 / 42.2 / 43.2 GF/s | 59.0 / 42.1 / 40.4 GF/s | **120.9%** / 99.8% / 93.5% |
| `zgemv(C)` (`c64`) | 64 / 256 / 1024 | — | 42.8 / 38.7 / 40.3 GF/s | 50.1 / 42.2 / 43.7 GF/s | **117.1% / 109.2% / 108.5%** |
| `dsymv` (`f64`) | 64 / 256 / 1024 | — | 25.8 / 35.2 / 34.6 GF/s | 26.7 / 37.2 / 30.8 GF/s | **103.3% / 105.9%** / 88.9% |
| `zhemv` (`c64`) | 64 / 256 / 1024 | — | 22.8 / 21.7 / 21.6 GF/s | 28.8 / 38.2 / 43.5 GF/s | **126.2% / 176.0% / 201.8%** |
| `dtrmv` (`f64`) | 64 / 256 / 1024 | — | 9.1 / 16.3 / 18.8 GF/s | 13.5 / 20.1 / 17.1 GF/s | **148.8% / 123.3%** / 91.2% |
| `dtrsv` (`f64`) | 64 / 256 / 1024 | — | 6.3 / 13.9 / 18.3 GF/s | 8.5 / 17.6 / 17.8 GF/s | **135.7% / 126.8%** / 97.4% |
| `ztrsv` (`c64`) | 64 / 256 / 1024 | — | 13.4 / 24.3 / 33.2 GF/s | 67.2 / 39.2 / 26.6 GF/s | **503.1% / 161.5%** / 80.0% |
| `dger` (`f64`) | 64 / 256 / 1024 | — | 15.0 / 15.3 / 15.6 GF/s | 23.0 / 18.6 / 19.2 GF/s | **153.7% / 121.6% / 123.0%** |
| `zgerc` (`c64`) | 64 / 256 / 1024 | — | 29.5 / 30.8 / 24.4 GF/s | 26.2 / 30.6 / 28.6 GF/s | 88.9% / 99.3% / **117.4%** |
| `dsyr2` (`f64`) | 64 / 256 / 1024 | — | 10.5 / 16.6 / 17.9 GF/s | 26.5 / 29.6 / 19.2 GF/s | **251.8% / 178.0% / 107.6%** |
| `dgbmv(bw=8)` (`f64`) | 1024 | — | 5.5 GF/s | 5.3 GF/s | 97.8% |
| `dspmv` (`f64`) | 1024 | — | 20.3 GF/s | 27.2 GF/s | **133.8%** |
| `dtpsv` (`f64`) | 1024 | — | 15.3 GF/s | 16.3 GF/s | **106.0%** |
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
| `strsm` (`f32`) | 256 / 512 / 1024 | — | 116.2 / 126.9 / 134.1 GF/s | 77.4 / 96.9 / 109.6 GF/s | 66.6% / 76.4% / 81.8% |
| `dtrsm` (`f64`) | 64 / 256 / 512 / 1024 | — | 21.8 / 42.3 / 48.6 / 55.7 GF/s | 23.0 / 42.2 / 51.2 / 52.2 GF/s | **105.5%** / 99.8% / **105.3%** / 93.7% |
| `ztrsm` (`c64`) | 64 / 256 / 512 / 1024 | — | 28.8 / 49.6 / 56.7 / 59.8 GF/s | 37.0 / 51.6 / 61.6 / 61.2 GF/s | **128.3% / 103.9% / 108.6% / 102.4%** |
| `dtrmm` (`f64`) | 256 / 512 / 1024 | — | 47.0 / 54.7 / 56.8 GF/s | 43.1 / 52.4 / 57.2 GF/s | 91.6% / 95.9% / **100.7%** |
| `ztrmm` (`c64`) | 256 / 512 / 1024 | — | 60.4 / 65.0 / 64.1 GF/s | 51.8 / 59.3 / 60.4 GF/s | 85.7% / 91.2% / 94.2% |
| `ssyrk` (`f32`) | 256 / 512 / 1024 | — | 118.8 / 127.7 / 131.2 GF/s | 104.9 / 117.7 / 126.2 GF/s | 88.2% / 92.2% / 96.3% |
| `dsyrk` (`f64`) | 256 / 512 / 1024 | — | 55.7 / 61.4 / 65.1 GF/s | 51.6 / 60.7 / 61.7 GF/s | 92.7% / 98.8% / 94.8% |
| `zherk` (`c64`) | 256 / 512 / 1024 | — | 61.8 / 65.7 / 67.0 GF/s | 61.0 / 64.5 / 64.1 GF/s | 98.7% / 98.1% / 95.7% |
| `dsyr2k` (`f64`) | 256 / 512 / 1024 | — | 62.1 / 63.6 / 64.4 GF/s | 57.1 / 60.2 / 63.0 GF/s | 91.9% / 94.6% / 97.9% |
| `zher2k` (`c64`) | 256 / 512 / 1024 | — | 65.3 / 68.3 / 67.4 GF/s | 62.0 / 66.1 / 65.2 GF/s | 95.0% / 96.8% / 96.8% |
| `dsymm` (`f64`) | 256 / 512 / 1024 | — | 64.1 / 64.3 / 63.3 GF/s | 59.9 / 65.1 / 64.8 GF/s | 93.4% / **101.2% / 102.5%** |
| `zhemm` (`c64`) | 256 / 512 / 1024 | — | 67.9 / 68.5 / 68.1 GF/s | 67.9 / 69.5 / 68.9 GF/s | **100.0% / 101.5% / 101.1%** |
| `dgemmt` (`f64`) | 64 / 256 / 512 / 1024 | — | 23.7 / 21.4 / 17.2 / 18.2 GF/s | 34.2 / 58.5 / 61.8 / 62.7 GF/s | **144.4% / 273.9% / 359.7% / 344.4%** |
| `LU Solve` (`nrhs=1`) | 64 / 256 / 1024 | 0.012 / 1.15 / — ms | 15.8 / 34.8 / 52.6 GF/s | 10.7 / 31.2 / 47.4 GF/s | **148.4%** / **111.7%** / **111.0%** |
| `sgetrf` / `dgetrf` / `zgetrf` | 1024 | — | 99.4 / 51.3 / 57.1 GF/s | 101.8 / 50.7 / 59.8 GF/s | 97.7% / **101.1%** / 95.5% |
| `Cholesky` (`cholesky_upper`) | 64 / 256 / 512 / 1024 | 0.915 ms (@256) | 8.7 / 28.5 / 40.0 / 49.2 GF/s | 10.5 / 29.5 / 35.6 / 47.3 GF/s | 83.1% / 96.7% / **112.3%** / **104.0%** |
| `spotrf(L)` / `dpotrf(L)` / `zpotrf(U)` | 1024 | — | 80.8 / 43.0 / 56.0 GF/s | 116.6 / 53.3 / 55.7 GF/s | 69.3% / 80.6% / **100.6%** |
| `dgetri` / `dpotri(U)` / `dtrtri(U)` | 1024 | — | 43.4 / 44.4 / 41.9 GF/s | 46.5 / 47.8 / 42.9 GF/s | 93.4% / 92.9% / 97.7% |
| `dsytrf(L)` / `zhetrf(U)` | 1024 | — | 36.0 / 47.3 GF/s | 29.3 / 47.8 GF/s | **122.7%** / 98.8% |
| `dgtsv` / `dptsv` / `dgbtrf(8)` / `dpbtrf(8)` | 4096 / 4096 / 1024 / 1024 | — | 0.047 / 0.036 / 0.033 / 0.030 ms | 0.054 / 0.038 / 0.058 / 0.046 ms | **115.1%** / **103.3%** / **173.5%** / **153.5%** |
| `QR` (`qr_householder`, `f64`) | 256 | 11.25 ms | 1.447 ms (30.9 GF/s) | 1.776 ms (25.2 GF/s) | **122.7%** |
| `sgeqrf` / `dgeqrf` / `zgeqrf` | 1024 | — | 85.0 / 43.4 / 51.8 GF/s | 66.7 / 35.6 / 52.5 GF/s | **127.4%** / **121.8%** / 98.6% |
| `dorgqr` / `zungqr` / `dormqr(L,T)` | 1024 | — | 42.2 / 51.3 / 46.8 GF/s | 36.8 / 45.3 / 34.7 GF/s | **114.5%** / **113.1%** / **134.9%** |
| `dgelqf` / `zgelqf` | 1024 | — | 30.5 / 44.0 GF/s | 30.6 / 46.1 GF/s | 99.4% / 95.5% |
| `dgeqp3` / `zgeqp3` | 1024 | — | 27.5 / 42.6 GF/s | 23.2 / 40.8 GF/s | **118.6%** / **104.6%** |
| `dgels` / `zgels` / `dgelsy` | 512 / 256 / 512 | — | 28.5 / 32.8 / 19.8 GF/s | 27.7 / 26.6 / 16.3 GF/s | **102.9%** / **123.2%** / **121.4%** |
| `eig_sym` / `dsyevd` (`f64`) | 256 | 35.97 ms | 4.917 ms | 4.108 ms | **83.5%** (~7.3x к baseline) |
| `ssyevd` / `zheevd` / `dsygvd` | 256 / 256 / 256 | — | 3.579 / 8.992 / 6.218 ms | 2.390 / 11.073 / 5.261 ms | 66.8% / **123.2%** / 84.6% |
| `SVD` / `dgesdd` (`f64`) | 256 | 173.21 ms | 9.831 ms | 8.317 ms | **84.6%** (~17.6x к baseline) |
| `sgesdd` / `zgesdd` | 256 / 512 | — | 6.438 / 118.964 ms | 4.652 / 107.065 ms | 72.3% / 90.0% |
| `dgehrd` | 256 / 512 | — | 30.8 / 30.9 GF/s (1.818 / 14.475 ms) | 27.1 / 27.5 GF/s | **113.5%** / **112.5%** |
| `dgees` / `zgees` / `dgeev` | 128 | — | 5.597 / 10.034 / 6.014 ms | 5.708 / 15.238 / 6.047 ms | **102.0%** / **151.9%** / **100.5%** |
| `dgges` / `zgges` | 256 | — | 163.690 / 527.346 ms | 129.540 / 342.399 ms | 79.1% / 64.9% |
| `sylvester` (`f64`) / `expm_f64` | 128 / 256 | — | 13.822 ms / 4.918 ms | 13.130 ms / — | 95.0% / — |

## Сводка замеров производительности (`MT`, 12 физических ядер Ryzen 9 5900X)

| Операция | Размер $N$ | `OpenBLAS MT` | `keel MT` | Отношение к `OpenBLAS MT` |
|---|---:|---:|---:|---:|
| `sgemm` (`f32`) | 1024 / 2048 | 410.0 / 665.4 GF/s (5.237 / 25.819 ms) | 545.4 / 811.6 GF/s (3.938 / 21.169 ms) | **133.0%** / **122.0%** |
| `dgemm` (`f64`) | 512 / 2048 | 236.6 / 331.7 GF/s (1.135 / 51.792 ms) | 255.1 / 393.5 GF/s (1.052 / 43.664 ms) | **107.8%** / **118.6%** |
| `cgemm` (`c32`) | 1024 / 2048 | 832.2 / 729.4 GF/s (10.322 / 94.217 ms) | 915.3 / 1049.7 GF/s (9.385 / 65.465 ms) | **110.0%** / **143.9%** |
| `zgemm` (`c64`) | 512 / 2048 | 311.3 / 420.7 GF/s (3.449 / 163.329 ms) | 457.4 / 485.1 GF/s (2.347 / 141.668 ms) | **146.9%** / **115.3%** |
| `dtrsm` (`f64`) | 1024 / 2048 | 148.6 / 214.1 GF/s | 148.2 / 222.2 GF/s | 99.8% / **103.8%** |
| `ztrmm` (`c64`) | 1024 | 228.1 GF/s (18.830 ms) | 247.9 GF/s (17.326 ms) | **108.7%** |
| `ssyrk` (`f32`) | 512 / 1024 | 312.9 / 490.5 GF/s | 417.0 / 624.8 GF/s | **133.3%** / **127.4%** |
| `zherk` (`c64`) | 512 / 1024 | 255.3 / 301.3 GF/s | 310.0 / 316.1 GF/s | **121.4%** / **104.9%** |
| `dsymm` (`f64`) | 512 / 1024 | 181.8 / 72.8 GF/s | 284.6 / 407.5 GF/s | **156.5%** / **559.4%** |
| `zhemm` (`c64`) | 512 / 1024 | 314.5 / 341.1 GF/s | 339.9 / 392.4 GF/s | **108.1%** / **115.1%** |
| `dgemmt` (`f64`) | 512 / 1024 | 21.6 / 27.3 GF/s (6.219 / 39.339 ms) | 179.2 / 237.0 GF/s (0.749 / 4.531 ms) | **830.5%** / **868.3%** |
| `la_solve(LU)` | 512 / 1024 | 39.9 / 48.6 GF/s | 51.3 / 100.1 GF/s | **128.5%** / **205.9%** |
| `dgetrf` / `zgetrf` | 1024 / 2048 (`d`) | 91.4 / 151.6 (`d`), 152.0 (`z`) GF/s | 102.4 / 177.8 (`d`), 183.0 (`z`) GF/s | **112.0%** / **117.3%** / **120.4%** |
| `dgeqrf` (`f64`) | 2048 | 64.1 GF/s (178.796 ms) | 76.4 GF/s (149.859 ms) | **119.3%** |
| `dgelqf` / `dgeqp3` | 1024 | 34.5 / 21.8 GF/s | 41.7 / 39.0 GF/s | **121.0%** / **179.2%** |
| `dgesdd` | 512 / 1024 | 49.540 / 303.234 ms | 46.585 / 269.435 ms | **106.3%** / **112.5%** |
| `dgehrd` | 512 | 25.0 GF/s (17.922 ms) | 45.2 GF/s (9.896 ms) | **181.1%** |

*(Примечание: на `cblas_dgemmt` OpenBLAS реализован как поколоночный цикл `gemv_thread`, а при установке `OPENBLAS_THREAD_TIMEOUT=18` для изоляции фонового spin OpenBLAS от последующих замеров `keel` часть циклов OpenBLAS с малым числом повторений оплачивает парковку потоков.)*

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
- **2026-11-29 (Этап 2 выполнен, коммит `ba2c985`):**
  - Расширены `include/keel/linalg/blas3.h`, `src/blas3_portable.cpp` и `src/blas3_highway.cpp`: `gemm` реализован для всех 4 типов (`f32, f64, c32, c64`) с поддержкой `MatrixLayout::ColMajor` и `MatrixLayout::RowMajor` и всех 9 комбинаций `(NoTrans, Trans, ConjTrans)`.
  - Убраны кучевые аллокации `A_trans`/`B_trans` (заменены на потоковую SIMD-упаковку с транспонированием/сопряжением на лету в 64B-буфер `keel::get_scratch(nullptr)`), убраны скалярные краевые циклы в микроядрах, добавлены развёртка `kk` на 4, `hwy::Prefetch` и беспаковочный fast-path для малых матриц (`2vec × 4`/`6` для real и `2vec × 3` с отложенным `Reverse2` для complex).
  - Комплексное микроядро `MicrokernelComplexInterleaved` (`2vec × 3` на 16 регистрах с чистыми `MulAdd` по `u`/`v` и `Reverse2` в эпилоге) дало 100% загрузку FMA без спиллов при сохранении побитовой эрмитовой симметрии для `A * A^H` и `A^H * A`.
  - Дополнены `tests/test_linalg.cpp`, `tests/verify_reference.py` (**31/31**), `benchmarks/bench_vs_openblas.cpp`. Все три сборки (`Release`, `NO_EXCEPTIONS_RTTI=ON`, `WITH_HIGHWAY=OFF`) прошли `ctest` **3/3**.
  - В `1T` против OpenBLAS: `dgemm` **103.6%–215.3%** (до `67.7 GF/s`), `dgemm(NT)` **103.1%–105.3%**, `zgemm` **99.5%–124.4%** (до `70.2 GF/s`), `zgemm(CN)` **101.8%–102.1%**, `cgemm` **95.5%–142.7%** (до `142.0 GF/s`), `sgemm` **88.9%–211.1%** (до `142.2 GF/s`). Следующий шаг — **Этап 3 (Полный BLAS Level 3)**.
- **2026-11-29 (Этап 3 выполнен, коммит `5ca8582`):**
  - В [`include/keel/linalg/blas3.h`](include/keel/linalg/blas3.h) добавлены все перегрузки Stage 3 (`trsm`, `trmm`, `syrk`, `herk`, `syr2k`, `her2k`, `symm`, `hemm`, `gemmt` для `f32, f64, c32, c64`, `ColMajor` и `RowMajor`).
  - Микроядра и упаковка `GEMM` вынесены в переиспользуемый заголовок `src/blas3_microkernels_inl.h` (multi-target без `#pragma once`) и `src/blas3_layout_inl.h`; Stage 3 реализован в `src/trsm_syrk_highway.cpp` и `src/trsm_syrk_portable.cpp` с нулём кучевых аллокаций (`keel::get_scratch(nullptr)` + стековые буферы) и строгой защитой от чтения неактивных треугольников, диагонали при `Unit` и мнимой части диагонали в `hemm`/`herk`/`her2k` (`NaN`-guard).
  - Реализованы рекурсивный `trsm` (базовый SIMD-решатель `32×32` с предвычисленными `inv_d` и развёрткой на `2 * N` столбцов + `gemm`), рекурсивный `trmm` (базовый `64×64` микроядерный блок поверх упакованного `B`), треугольный `gemmt`/`syrk`/`herk`/`syr2k`/`her2k` и симметрично/эрмитово-панельный `symm`/`hemm` (повторно использующие быстрые `PackA`/`PackB` на внедиагональных макроблоках).
  - Дополнены [`tests/test_linalg.cpp`](tests/test_linalg.cpp) (`test_blas3_stage3_full`), [`tests/verify_reference.py`](tests/verify_reference.py) (**45/45**) и [`benchmarks/bench_vs_openblas.cpp`](benchmarks/bench_vs_openblas.cpp). Все три сборки (`Release`, `KEEL_LINALG_NO_EXCEPTIONS_RTTI=ON`, `KEEL_LINALG_WITH_HIGHWAY=OFF`) прошли `ctest` **3/3**.
  - В `1T` против OpenBLAS: `dtrsm` **93.7%–105.5%**, `ztrsm` **102.4%–128.3%**, `strsm` **60.8%–81.8%** (`109.6 GF/s` при `N=1024`), `dtrmm` **91.6%–100.7%**, `ztrmm` **85.7%–94.2%**, `ssyrk` **88.2%–96.3%**, `dsyrk` **92.7%–98.8%**, `zherk` **95.7%–98.7%**, `dsyr2k` **91.9%–97.9%**, `zher2k` **95.0%–96.8%**, `dsymm` **93.4%–102.5%**, `zhemm` **100.0%–101.5%**, `dgemmt` **144.4%–359.7%**. За счёт ускорения `trsm`/`syrk` косвенно вырос `cholesky_upper` (`40.2 GF/s`, `82.5%` при `N=1024`). Следующий шаг — **Этап 4 (Полный BLAS Level 2)**.
- **2026-11-29 (Этап 4 выполнен, коммит `597ac55`):**
  - В [`include/keel/linalg/blas2.h`](include/keel/linalg/blas2.h) добавлены все 25 операций BLAS Level 2 для `f32, f64, c32, c64` (`ColMajor` и `RowMajor`, произвольные `isize` шаги `incx`/`incy`, включая отрицательные): плотные (`gemv`, `symv`, `hemv`, `trmv`, `trsv`, `ger`, `geru`, `gerc`, `syr`, `her`, `syr2`, `her2`), ленточные (`gbmv`, `sbmv`, `hbmv`, `tbmv`, `tbsv`) и упакованные (`spmv`, `hpmv`, `tpmv`, `tpsv`, `spr`, `hpr`, `spr2`, `hpr2`).
  - Реализованы общие адаптеры раскладки/шагов (`src/blas2_layout_inl.h`), portable-ветка (`src/blas2_portable.cpp`) и Highway SIMD ядра (`src/blas2_highway.cpp`): L1-strip-mined 8-колоночный/4-строчный `gemv` (interleaved SIMD для комплексного `c32`/`c64`), двунаправленный 4/2-колоночный `symv`/`hemv`, блочные `kNb=64` `trmv` и `trsv` поверх быстрых `gemv`, векторизованные rank-1/rank-2 и SIMD-сегментные ядра для banded и packed матриц с `NaN`-guard для `beta == 0`, `Unit`-диагонали и мнимой части эрмитовой диагонали.
  - Расширены [`tests/test_linalg.cpp`](tests/test_linalg.cpp) (`test_blas2_stage4_full`), [`tests/verify_reference.py`](tests/verify_reference.py) (**63/63**) и [`benchmarks/bench_vs_openblas.cpp`](benchmarks/bench_vs_openblas.cpp). Все три сборки (`Release`, `NO_EXCEPTIONS_RTTI=ON`, `WITH_HIGHWAY=OFF`) прошли `ctest` **3/3**.
  - В `1T` против OpenBLAS: `sgemv` **90.9%–98.6%**, `dgemv` **94.7%–129.7%**, `dgemv(T)` **101.0%–115.3%**, `zgemv` **93.5%–120.9%**, `zgemv(C)` **108.5%–117.1%**, `dsymv` **88.9%–105.9%**, `zhemv` **126.2%–201.8%**, блочные `dtrmv` **91.2%–148.8%**, `dtrsv` **97.4%–135.7%**, `ztrsv` **80.0%–503.1%**, `dger` **121.6%–153.7%**, `zgerc` **88.9%–117.4%**, `dsyr2` **107.6%–251.8%**, `dgbmv(bw=8)` **97.8%**, `dspmv` **133.8%**, `dtpsv` **106.0%**. Следующий шаг — **Этап 5 (Линейные решатели и треугольные/ленточные факторизации)**.
- **2026-11-29 (Этап 5 выполнен, коммит `95d2f0a`):**
  - В [`include/keel/linalg/types.h`](include/keel/linalg/types.h), [`include/keel/linalg/blas3.h`](include/keel/linalg/blas3.h) и [`include/keel/linalg/lapack_solve.h`](include/keel/linalg/lapack_solve.h) добавлены `MatrixNorm`, `lu_panel` на `f32, f64, c32, c64` и полный API прямых решателей Этапа 5: `matrix_norm`, `sym_norm`, `herm_norm`, `tri_norm`, `row_permute`, `lu_factor`, `lu_factor_general`, `lu_solve`, `lu_inv`, `lu_rcond`, `equilibrate`, `la_solve`, `matrix_inv`, `cholesky_factor`, `cholesky_upper`, `cholesky_solve`, `cholesky_inv`, `cholesky_rcond`, `cholesky_pivoted`, `ldl_factor`, `ldl_bunch_kaufman` (`_solve`, `_inv`), `sym_bunch_kaufman` (`_solve`, `_inv`), `tri_solve`, `tri_inv`, `tri_rcond`, `tridiag_solve`, `spd_tridiag_solve`, `band_lu_factor`, `band_lu_solve`, `band_cholesky_factor`, `band_cholesky_solve`.
  - Реализация разнесена по модулям [`src/lu.cpp`](src/lu.cpp), [`src/cholesky_ldl.cpp`](src/cholesky_ldl.cpp), [`src/band_tridiag.cpp`](src/band_tridiag.cpp), [`src/solve.cpp`](src/solve.cpp) и [`src/solve_internal.h`](src/solve_internal.h) поверх BLAS3 (`syrk`/`herk`/`trsm`/`gemm`) и `lu_panel`, с оценщиком 1-нормы Хагера–Хайема для `rcond`.
  - Расширены [`tests/test_linalg.cpp`](tests/test_linalg.cpp) (`test_stage5_solvers_full`), [`tests/verify_reference.py`](tests/verify_reference.py) (**80/80 PASS**) и [`benchmarks/bench_vs_openblas.cpp`](benchmarks/bench_vs_openblas.cpp). Все три сборки (`Release`, `NO_EXCEPTIONS_RTTI=ON`, `WITH_HIGHWAY=OFF`) прошли `ctest` **3/3**.
  - В `1T` против OpenBLAS: `la_solve(LU)` **111.0%–252.0%**, `sgetrf` **97.7%–164.7%**, `dgetrf` **101.1%–194.1%**, `zgetrf` **92.8%–109.0%**, `cholesky_upper` **83.1%–112.3%**, `zpotrf(U)` **99.7%–110.3%**, `spotrf(L)` **60.1%–70.8%**, `dpotrf(L)` **66.3%–80.6%**, `dgetri` **93.4%**, `dpotri(U)` **92.9%**, `dtrtri(U)` **97.7%**, `dsytrf(L)` **122.7%**, `zhetrf(U)` **98.8%**, `dgtsv` **115.1%**, `dptsv` **103.3%**, `dgbtrf(bw=8)` **173.5%**, `dpbtrf(kd=8)` **153.5%**.
- **2026-11-29 (Этап 6 выполнен, коммит `b730fcc`):**
  - В [`include/keel/linalg/lapack_decomp.h`](include/keel/linalg/lapack_decomp.h) обобщён на `f32, f64, c32, c64` и добавлен полный блочный API Этапа 6: компактный WY (`householder_gen`), `qr_factor` / `qr_generate` / `qr_multiply`, `lq_*`, `ql_*`, `rq_*`, `rz_factor` / `rz_multiply`, блочный `qr_pivoted_factor` (`*geqp3`) / `qr_pivoted`, `qr_householder`, линейный МНК (`lstsq` / `lstsq_pivoted` / `lstsq_svd`), а также обобщённые обновления факторизаций (`qr_update`, `qr_insert_col`, `qr_delete_col`, `qr_insert_row`, `qr_delete_row`, `cholesky_update`, `rref`) и перевод `la_solve(m > n)` на блочный `lstsq`.
  - Реализация оформлена в [`src/qr_internal.h`](src/qr_internal.h), [`src/qr_lq.cpp`](src/qr_lq.cpp) и [`src/lstsq.cpp`](src/lstsq.cpp) поверх BLAS-3 `gemm`/`trmm` (компактный WY `larft`/`larfb`), с без-вычитательной оценкой малого сингулярного числа в `laic1_step` и кэш-дружественным однопроходным обновлением строки `GEMV` + выборочным пересчётом норм в `qr_pivoted_factor`.
  - Дополнены [`tests/test_linalg.cpp`](tests/test_linalg.cpp) (`test_stage6_qr_lstsq_full`), [`tests/verify_reference.py`](tests/verify_reference.py) (**98/98 PASS**) и [`benchmarks/bench_vs_openblas.cpp`](benchmarks/bench_vs_openblas.cpp). Все три сборки (`Release`, `NO_EXCEPTIONS_RTTI=ON`, `WITH_HIGHWAY=OFF`) прошли `ctest` **3/3**.
  - В `1T` против OpenBLAS на `N=1024`: `sgeqrf` **127.4%** (`85.0 GF/s`), `dgeqrf` **121.8%** (`43.4 GF/s`), `zgeqrf` **98.6%** (`51.8 GF/s`), `dorgqr` **114.5%**, `zungqr` **113.1%**, `dormqr(L,T)` **134.9%**, `dgelqf` **99.4%**, `zgelqf` **95.5%**, `dgeqp3` **118.6%**, `zgeqp3` **104.6%**, а также `qr_householder(256)` **122.7%** (`1.447 ms` против `11.25 ms` baseline), `dgels(512)` **102.9%**, `zgels(256)` **123.2%** и `dgelsy(512)` **121.4%**.
- **2026-11-29 (Этап 7 выполнен, коммит `66ec42c`):**
  - В [`include/keel/linalg/lapack_eigen.h`](include/keel/linalg/lapack_eigen.h), [`include/keel/linalg/lapack_decomp.h`](include/keel/linalg/lapack_decomp.h) и [`include/keel/linalg/matfun.h`](include/keel/linalg/matfun.h) обобщён на `f32, f64, c32, c64` и добавлен полный спектральный и функциональный API Этапа 7: `SvdJob` (`None`/`Thin`/`All`), `svd` / `svd_values` / `svd_thin` / `svd_full` / `svd_truncated` / `pinv` / `matrix_rank` / `matrix_cond` / `null_space` / `orth` / `subspace_angles`, `EigJob` / `EigRange`, `eig_sym` / `eig_herm` / `eig_sym_select` / `eig_herm_select` / `eig_herm_generalized` (типы 1/2/3), `hessenberg_factor` / `hessenberg_generate`, `schur_real` / `schur_complex` / `schur_reorder_real` / `schur_reorder_complex` / `rsf2csf`, `eig_general` (`geev`), `qz_real` / `qz_complex` / `qz_reorder_real` / `qz_reorder_complex` / `qz_eigenvectors_real` / `qz_eigenvectors_complex`, `gsvd`, `expm` / `logm` / `sqrtm` / `funm` / `expmv` / `sylvester`, а также `lsqnonneg` (`f32`/`f64`).
  - Реализация оформлена в [`src/svd.cpp`](src/svd.cpp), [`src/eig_sym.cpp`](src/eig_sym.cpp), [`src/eig_schur.cpp`](src/eig_schur.cpp), [`src/qz.cpp`](src/qz.cpp), [`src/matrix_functions.cpp`](src/matrix_functions.cpp), [`src/special_solvers.cpp`](src/special_solvers.cpp), [`src/eigen_internal.h`](src/eigen_internal.h) и [`src/lstsq.cpp`](src/lstsq.cpp): QR/LQ-сжатие вытянутых матриц + блочная бидиагонализация (`labrd`) + Divide-and-Conquer (`bdsdc`/`bdsqr`) + быстрый путь Якоби (`n <= 32 && m <= 64`), блочная тридиагонализация (`latrd` + `syr2k`/`her2k`) + `stedc`/`sterf`/`stebz`+`stein`, блочный Хессенберг (`lahr2`) + Multi-Shift QR с Aggressive Early Deflation (`laqr0`) + блочный `trevc3`, вещественный и комплексный `QZ` с перестановками, вещественный и комплексный Sylvester (Bartels–Stewart), Паде `[13/13]`/`[7/7]` `expm`, inverse scaling & squaring `logm`, Björck–Hammarling `sqrtm`, Парлетт `funm`, Крылов `expmv` и GSVD Пейджа–Саундерса.
  - Расширены [`tests/test_linalg.cpp`](tests/test_linalg.cpp) (`test_stage7_eigen_svd_matfun_full`, `test_stage7_common_type`, `test_stage7_real_complex_pairs`), [`tests/verify_reference.py`](tests/verify_reference.py) (**111/111 PASS**) и [`benchmarks/bench_vs_openblas.cpp`](benchmarks/bench_vs_openblas.cpp). Все три сборки (`Release`, `NO_EXCEPTIONS_RTTI=ON`, `WITH_HIGHWAY=OFF`) прошли `ctest` **3/3**.
  - В `1T` против OpenBLAS и Stage 0 baseline: `dsyevd(256)` **83.5%** (`4.917 ms`, ~7.3x быстрее `35.97 ms` baseline), `zheevd(256/512)` **123.2% / 131.9%**, `dgesdd(256/512)` **84.6% / 92.5%** (`9.831 ms` на `256`, ~17.6x быстрее `173.21 ms` baseline), `zgesdd(256/512)` **92.0% / 90.0%**, `dgehrd(256/512)` **113.5% / 112.5%** (`30.8 / 30.9 GF/s`), `dgees(128)` **102.0%**, `zgees(128)` **151.9%**, `dgeev(128)` **100.5%**, `zgges(128)` **139.7%**, `sylvester(128)` **95.0%**. Следующий шаг — **Этап 8 (Финальный: многопоточность поверх готовых `1T`-ядер)**.
- **2026-11-29 (Этап 8 выполнен — все этапы 0–8 завершены):**
  - В [`include/keel/linalg/types.h`](include/keel/linalg/types.h), [`src/linalg_internal.h`](src/linalg_internal.h) и [`src/blas_common.cpp`](src/blas_common.cpp) возвращена авто-настройка `get_num_threads()` по физическим ядрам (`0u` по умолчанию -> `12` физических ядер на Ryzen 9 5900X 12C/24T по `/proc/cpuinfo` и `thread_siblings_list`), сохранена `set_num_threads(u32)` и реализован пул `LinalgTeamPool` с `TeamBarrier` и окном warm-spin 2 мс + `try_lock` fallback при одновременных внешних потоках.
  - В [`src/blas3_microkernels_inl.h`](src/blas3_microkernels_inl.h), [`src/blas3_highway.cpp`](src/blas3_highway.cpp), [`src/trsm_syrk_highway.cpp`](src/trsm_syrk_highway.cpp), [`src/blas3_layout_inl.h`](src/blas3_layout_inl.h), [`src/blas3_portable.cpp`](src/blas3_portable.cpp) и [`src/trsm_syrk_portable.cpp`](src/trsm_syrk_portable.cpp) внедрён 2D BLIS-параллелизм с совместной упаковкой `A_pack`/`B_pack`, выровненным `nc_step` при малом хвосте, раздельными `HWY_NOINLINE` `*Single`/`*MtWorker` путями и SROA-исправлением микроядер (`j < kNr`), полностью исключившим деградацию `1T` (`dgemm(256)` = `65.3 GF/s`, `sgemm(512)` = `134.3 GF/s`, `dsymm(512)` = `65.4 GF/s`).
  - В [`src/blas2_highway.cpp`](src/blas2_highway.cpp), [`src/eigen_internal.h`](src/eigen_internal.h), [`src/eig_sym.cpp`](src/eig_sym.cpp) и [`src/svd.cpp`](src/svd.cpp) добавлен параллелизм для крупных BLAS-2 (`gemv`, `symv`/`hemv`, `ger`, `syr`/`her`, `syr2`/`her2` с по-столбцовым L1-обновлением `axpy`) и секулярных решателей / верхних поддеревьев Divide-and-Conquer (`stedc`, `bdsdc`) с откалиброванными порогами FLOPs и байт.
  - Расширены [`tests/test_linalg.cpp`](tests/test_linalg.cpp) (`test_stage8_multithreading`) и [`benchmarks/bench_vs_openblas.cpp`](benchmarks/bench_vs_openblas.cpp) (`run_mt_large_bench` для `N = 2048`/`1024`). Пройдены все 4 конфигурации `ctest` (`build`, `build-noexc`, `build-portable`, `build-nothreads` — **3/3 PASSED** в каждой) и эталонная проверка SciPy/NumPy (**111/111 PASS**).
  - Дополнительно (дожим `sgemm`/`zgemm`/`symm`/`syrk` `MT`): в [`src/linalg_internal.h`](src/linalg_internal.h) `choose_2d_grid` переведён на тайл-точную балансировку (`4x3`), в [`src/blas3_microkernels_inl.h`](src/blas3_microkernels_inl.h) добавлены префетч пересечения 4 КБ страниц и константная развёртка `kNr` в `PackB*`, в [`src/blas3_highway.cpp`](src/blas3_highway.cpp) и [`src/trsm_syrk_highway.cpp`](src/trsm_syrk_highway.cpp) петля `MT` переведена на классический порядок BLIS `jc -> pc -> приватный L2 A_pack` (240–288 КБ на поток без кросс-CCD `a_pack_slab`) с равномерным `nc_step`, а в [`benchmarks/bench_vs_openblas.cpp`](benchmarks/bench_vs_openblas.cpp) добавлен `OPENBLAS_THREAD_TIMEOUT=18`.
  - Финальные замеры `MT` (`12` ядер, `ctest` 3/3 PASSED на всех 4 конфигурациях, SciPy/NumPy **111/111 PASS**): `sgemm(1024/2048)` **545.4 / 811.6 GF/s**, `zgemm(512/2048)` **457.4 / 485.1 GF/s** (**146.9% / 115.3%**), `cgemm(1024/2048)` **915.3 / 1049.7 GF/s**, `dgemm(256/2048)` **210.8 / 393.5 GF/s**, `dsymm(1024)` **407.5 GF/s**, `zhemm(1024)` **392.4 GF/s**, `ssyrk(1024)` **624.8 GF/s**, `dtrsm(2048)` **222.2 GF/s**, `la_solve(1024)` **100.1 GF/s**, `dgesdd(1024)` **269.435 ms** (**112.5%**), `dgehrd(512)` **45.2 GF/s** (**181.1%**).
