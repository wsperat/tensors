# Tensors and Views

The main owned types are:

- `Array2<T>`
- `Array3<T>`
- `ArrayN<T>`

The main borrowed types are:

- `ArrayView2<'a, T>`
- `ArrayViewMut2<'a, T>`
- `ArrayView3<'a, T>`
- `ArrayViewMut3<'a, T>`
- `ArrayViewN<'a, T>`
- `ArrayViewMutN<'a, T>`

## 3D Matrix Slices

`Array3` can expose 2D matrix views by fixing one axis:

```rust
use tensors::{Array3, Axis3};

let tensor = Array3::from_fn([2, 3, 4], |i, j, k| i * 100 + j * 10 + k);
let day = tensor.matrix_at(Axis3::Axis0, 1)?;

assert_eq!(day.shape(), [3, 4]);
# Ok::<(), tensors::Error>(())
```

## Mode Unfolding and Folding

Mode unfolding converts a 3D tensor into a matrix:

- mode 0: `[i, j, k] -> [i, j * k]`
- mode 1: `[i, j, k] -> [j, i * k]`
- mode 2: `[i, j, k] -> [k, i * j]`

```rust
use tensors::{Array3, Axis3};

let tensor = Array3::from_fn([2, 3, 4], |i, j, k| i * 100 + j * 10 + k);
let unfolded = tensor.unfold(Axis3::Axis1);
let folded = Array3::fold(Axis3::Axis1, [2, 3, 4], unfolded.view())?;

assert_eq!(folded.as_slice(), tensor.as_slice());
# Ok::<(), tensors::Error>(())
```
