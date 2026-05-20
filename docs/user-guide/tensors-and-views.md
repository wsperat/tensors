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

## NumPy-Style Operations

Array arithmetic methods return new arrays and do not mutate their inputs:

```rust
use tensors::Array2;

let a = Array2::from_vec([2, 2], vec![1.0, 2.0, 3.0, 4.0])?;
let b = Array2::from_vec([2, 2], vec![10.0, 20.0, 30.0, 40.0])?;

let sum = a.add(b.view())?;
let product = a.hadamard(b.view())?;

assert_eq!(sum.as_slice(), &[11.0, 22.0, 33.0, 44.0]);
assert_eq!(product.as_slice(), &[10.0, 40.0, 90.0, 160.0]);
assert_eq!(a.as_slice(), &[1.0, 2.0, 3.0, 4.0]);
# Ok::<(), tensors::Error>(())
```

For memory-sensitive code, use `*_into` variants to reuse an output allocation:

```rust
use tensors::Array2;

let a = Array2::from_vec([2, 2], vec![1.0, 2.0, 3.0, 4.0])?;
let b = Array2::from_vec([2, 2], vec![10.0, 20.0, 30.0, 40.0])?;
let mut out = Array2::zeros([2, 2]);

a.add_into(b.view(), out.view_mut())?;

assert_eq!(out.as_slice(), &[11.0, 22.0, 33.0, 44.0]);
# Ok::<(), tensors::Error>(())
```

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
