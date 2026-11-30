# TODO: Унификация `StridedMatRef` и вывода типов шаблонов в `matfun.h` и специализированных `detail::*` алгоритмах

- **Статус**: Предложение (Backlog, P2 / 100% аддитивно, без ломающих изменений)
- **Базовая версия**: `keel_linalg 1.2.0` (`keel 1.3.0`)
- **Затронутые заголовки**:
  - `include/keel/linalg/matfun.h`
  - `include/keel/linalg/lapack_solve.h`
  - `include/keel/linalg/lapack_decomp.h`
  - `include/keel/linalg/lapack_eigen.h`

---

## 1. Контекст и текущее состояние

В `keel_linalg 1.2.0` весь базовый стек BLAS Level 1/2/3 (`blas1.h`, `blas2.h`, `blas3.h`) и основной стек LAPACK (`lapack::*` с ведущим размером `lda`) полностью переведены на:
1. Zero-copy работу со срезами (`StridedVecRef`, `MutStridedVecRef`, `StridedMatRef`, `MutStridedMatRef`, `RowMatRef`, `MutRowMatRef`), включая прямую передачу `A.row(i)`, `A.col(j)`, `A.diag(k)` и `A.submatrix(...)`.
2. Бесшовный вывод шаблонного параметра `T` при смешанных константных и мутабельных view (через невыводимый `ScalarOf<T>` и диспетчеризацию `AnyMatView` / `AnyMutMatView`).

Осознанно за пределами `1.2.0` осталась небольшая группа высокоуровневых матричных функций (`matfun.h`) и специализированных алгоритмов поверх внутренних packed-ядер `namespace keel::linalg::detail`, которые сейчас принимают только непрерывные `MatRef<T>` / `MutMatRef<T>`.

---

## 2. Что предлагается сделать

### Часть A. Эргономика вывода `T` на смешанных `MutMatRef` / `MatRef` (`ScalarOf<T>`)

В `include/keel/linalg/matfun.h` сейчас параметр `T` выводится одновременно из входных и выходных аргументов:

```cpp
// Сейчас в matfun.h:
template <LinalgScalar T>
[[nodiscard]] inline Error expm(MatRef<T> a, MutMatRef<T> x_out, Allocator* alloc = nullptr);
```

Если вызывающий код передаёт `MutMatRef<f64> a` и `MutMatRef<f64> x_out`, прямой вызов `expm(a, x_out)` не выводит `MdRef<T, 2, LayoutLeft>` из `MutMdRef<f64, 2, LayoutLeft>` без явного `a.as_ref()` или `expm<f64>(...)`.

**Решение**:
Заменить вторичные/входные параметры на невыводимый `ScalarOf<T>` (по тому же паттерну, что уже применён в `blas1.h`–`blas3.h` и `lapack_*.h`), чтобы `T` однозначно выводился по целевому выходному буферу (или первому матричному аргументу):

```cpp
template <LinalgScalar T>
[[nodiscard]] inline Error expm(MatRef<ScalarOf<T>> a, MutMatRef<T> x_out, Allocator* alloc = nullptr);

template <LinalgScalar T>
[[nodiscard]] inline Error sylvester(
    MatRef<ScalarOf<T>> a,
    MatRef<ScalarOf<T>> b,
    MatRef<ScalarOf<T>> c,
    MutMatRef<T> x_out,
    Allocator* alloc = nullptr
);

template <LinalgScalar T>
[[nodiscard]] inline Error expmv(
    MatRef<ScalarOf<T>> a,
    ArrayRef<ScalarOf<T>> v,
    RealOf<T> t,
    MutArrayRef<T> out,
    Allocator* alloc = nullptr
);
```

Аналогично проверить оставшиеся обёртки над `detail::*` (`expm`, `sqrtm`, `logm`, `funm`, `sylvester`, `expmv`, `qz_real`, `eig_sym_generalized` и др.).

---

### Часть B. Поддержка `StridedMatRef` / `MutStridedMatRef` (`submatrix(...)` и `RowMatRef`)

Разделить оставшиеся функции на две группы в зависимости от внутренней структуры алгоритма:

#### Подход B1 — Продвижение ядра из `detail::*` в `lapack::*(..., lda)` (истинный zero-copy in-place)
Применять там, где алгоритм работает на месте без выделения $O(n^2)$ копии матрицы и где ведущий размер `lda` даёт реальный zero-copy выигрыш на подматрицах (например, в блочных алгоритмах фильтрации Калмана, MPC и подпространственных методах):

| Заголовок | Функции | Примечание |
| :--- | :--- | :--- |
| `lapack_decomp.h` | `cholesky_update`, `qr_update`, `rref`, `svd_jacobi_inplace` | Прямая работа по столбцам с шагом `lda` (`r_mat + j * ldr`, `a + j * lda`) без временных матриц. |
| `lapack_eigen.h` | `balance_matrix`, `hess_reduce`, `ordschur_real`, `ordschur_complex`, `qz_real`, `ordqz_real`, `qz_real_eigenvectors` | Естественное продолжение уже strided `lapack::schur_real` / `lapack::schur_complex` (`lda`, `ldu`, `ldt`). |

#### Подход B2 — Граничная упаковка через `ArenaTemp` / `Allocator*` в обёртке `StridedMatRef`
Применять там, где сам численный метод по природе алгоритма (Padé scaling & squaring со степенями матрицы, разложение Шура + уравнение Сильвестра, активные множества NNLS) всё равно выделяет несколько внутренних буферов $O(n^2)$:

| Заголовок | Функции | Примечание |
| :--- | :--- | :--- |
| `matfun.h` | `expm`, `sqrtm`, `logm`, `funm`, `sylvester`, `expmv` | Для непрерывного `ColMajor` (`stride(0) == 1 && stride(1) == rows`) вызывать `detail::*` напрямую без копии; для `submatrix` / `RowMatRef` упаковать вход во временный буфер из `alloc` (или `get_scratch()`) и распаковать результат в `MutStridedMatRef`. |
| `lapack_eigen.h` | `eig_general`, `schur_eigenvectors_real`, `schur_eigenvectors_complex`, `rsf2csf`, `cdf2rdf`, `eig_sym_generalized`, `eigs_sym_generalized_smallest_abs` | Для `ColMajor` с `lda == rows` — zero-copy fast path, для произвольного `StridedMatRef` — граничная упаковка/распаковка; для `expmv` можно также принимать `StridedVecRef<ScalarOf<T>> v` и `MutStridedVecRef<T> out`. |
| `lapack_decomp.h` | `gsvd_values`, `gsvd_full`, `lsqnonneg`, `qr_insert_col`, `qr_delete_col`, `qr_insert_row`, `qr_delete_row`, `qr_householder`, `qr_pivoted` | Сохранить простые packed-ядра в `src/`, добавив `StridedMatRef` / `AnyMatView` обёртки с fast path при `is_contiguous<LayoutLeft>()`. |
| `lapack_solve.h` | `matrix_inv`, `cholesky_upper`, `ldl_factor` | Out-of-place помощники (при этом in-place аналоги `lu_invert`, `cholesky_factor`, `ldl_bunch_kaufman` уже поддерживают zero-copy `StridedMatRef`). |

---

## 3. Ожидаемый контракт и критерии приёмки

1. **100% обратная совместимость**: все существующие вызовы с `MatRef<T>` / `MutMatRef<T>` продолжают попадать в прямую перегрузку без лишних копий и без изменения сигнатур.
2. **Единообразие API**: любую функцию `keel::linalg::*` можно вызвать на:
   - `MatRef<T>` / `MutMatRef<T>` (прямой fast path),
   - `A.submatrix(...)` (`StridedMatRef<T>` / `MutStridedMatRef<T>`),
   - `RowMatRef<T>` / `MutRowMatRef<T>` (для подходов B2 — автоматически через упаковку, для B1 — проверка `extract_col_major_lda` с возвратом `ErrorCode::InvalidArgument` при несовместимом шаге либо поддержка транспонирования там, где это математически эквивалентно).
3. **Обработка `0`-размерных входов**: при `n == 0` (и согласованных размерах выходных view) возвращать `Error::ok()`, при расхождении размеров — `Error{ErrorCode::InvalidArgument}`.
4. **Чистота сборки**: `0` макросов `#define`, `0` предупреждений под MSVC `/W4 /WX` и `clang-cl /W4 /WX` (Highway + Portable), прохождение `test_guidelines_headers` и `test_header_purity`.
