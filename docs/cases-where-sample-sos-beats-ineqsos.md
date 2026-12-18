# Các bài có lời giải mẫu SOS đẹp mà IneqSOS chưa đạt được

Tài liệu để brainstorm cải tiến thuật toán. Mọi lời giải mẫu dưới đây đã được kiểm lại bằng sympy (hiệu hai vế = 0, số học chính xác). Output của IneqSOS là của bản mới nhất trên `main` (commit `1407662`), chạy với `--time-limit 300`.

Ký hiệu: `Σ_cyc f(a,b,c) = f(a,b,c) + f(b,c,a) + f(c,a,b)`. "Bình phương" = một số hạng `λ·W·q²` (W là tích các giả thiết ≥ 0).

## Tóm tắt

| Bài | Lời giải mẫu | IneqSOS chế độ thường | IneqSOS chế độ đẹp (`--nice`) |
|---|---|---|---|
| 1. p27 (bậc 7, phân thức) | nhân `(a+b+c)`, 9 bình phương, hệ số 1 và 3/4 | PROVED 18 s, 38 bình phương, hệ số tới ~10^33, nhân `11111a+5941b+3749c` | UNKNOWN sau 300 s (cả `--cyc`) |
| 2. Bậc 6 ba biến thực | 5 bình phương, hệ số 1/21, 1/28, 1/84 | PROVED 14 s, 9 bình phương, mẫu số tới ~10^56 | UNKNOWN sau 300 s (cả `--cyc`) |
| 3. VMF (có Schur) | 7 bình phương + `270abc·Schur` | — | PROVED 3.6 s nhưng 27 bình phương; với `--schur`: 13 bình phương + `78abc·Schur` |

Các bài IneqSOS đã ra đúng hoặc gần đúng lời giải mẫu (dùng làm đối chứng) ở cuối file.

---

## 1. Bài p27 — chưa ra lời giải đẹp

**Đề:** a, b, c > 0. Chứng minh

```
9(a²b + b²c + c²a) + (a²+b²+c²−ab−bc−ca)³/(27abc) ≥ (a+2b)(b+2c)(c+2a)
```

Lệnh: `python sui-sos.py --vars "a,b,c" --cond "a>0,b>0,c>0" --expr "9*(a^2*b+b^2*c+c^2*a)+(a^2+b^2+c^2-a*b-b*c-c*a)^3/(27*a*b*c)-(a+2*b)*(b+2*c)*(c+2*a)"`

**Lời giải mẫu** (đã kiểm: `27abc(a+b+c)·F − RHS = 0`):

```
27abc(a+b+c)·(LHS − RHS)
  = Σ_cyc a·(a³ − 3a²b − 3a²c + 12abc + b³ − 9b²c + c³)²
  + 3/4 · Σ_cyc bc(16a + 7c)·(a² + 2ab − 3ac − b² + bc)²
  + 3/4 · Σ_cyc b·(2a³ − 4a²b − 7a²c + 2ab² − 2abc + 9ac² − b²c + 3bc² − 2c³)²
```

Đặc điểm: multiplier `a+b+c`; trọng số `a`, `b`, `bc(16a+7c)` (một trọng số **tuyến tính không phải giả thiết thuần** mà là `16a+7c`); hệ số 1 và 3/4; 9 bình phương.

**Điểm dấu bằng** (tìm bằng số, chuẩn hóa c = 1): `(1,1,1)` và một quỹ đạo vòng vô tỉ ≈ `(2.34730, 0.28312, 1)` (các hoán vị vòng ≈ `(3.53209, 8.29086, 1)`, `(0.12061, 0.42602, 1)` sau chuẩn hóa).

**IneqSOS hiện tại:**
- Chế độ thường: PROVED 18.3 s nhưng xấu: 38 bình phương, mẫu chung `27abc(11111a + 5941b + 3749c)`, hệ số như `1/459450798336466724811419536911624`. Đầu output:
  ```
  F = [ 1/146913*(a)*(22980*a^3 - 47915*a^2*b - 8808*a^2*c + ...)^2
      + 1/220324741044681*(a)*(1144971279*a^3 - ...)^2 + ... ]
      / (27*a*b*c*(11111*a + 5941*b + 3749*c))
  ```
- `--nice`: UNKNOWN sau 316 s. `--nice --cyc`: UNKNOWN sau 338 s.

**Chẩn đoán đã biết (từ phiên trước):**
- Ngoặc bậc 3 ứng với trọng số `a` trong lời giải mẫu là tổ hợp của **đủ 6** vectơ cơ sở kernel (sau LLL), với hệ số (−5, −2, 3, 1, 2, 1). LP chỉ chọn trong danh sách ngoặc liệt kê sẵn nên không với tới.
- Multiplier mà LP tìm được là `11111a + 5941b + 3749c`, không phải `a+b+c`; với nó, các hệ số cuối cùng rất lớn. (Chưa đo riêng chứng chỉ này đến từ LP hay từ SDP + làm tròn.)
- Trọng số `bc(16a+7c)` không nằm trong từ điển trọng số (chỉ có tích các giả thiết `a, b, c`).

---

## 2. Bài bậc 6 ba biến (x, y, z thực) — chưa ra lời giải đẹp

**Đề:** x, y, z ∈ ℝ. Chứng minh

```
2(x⁶ + y⁶ + z⁶) + xyz(x³ + y³ + z³) ≥ 3(x⁵y + y⁵z + z⁵x)
```

Lệnh: `python sui-sos.py --vars "x,y,z" --cond "" --expr "2*(x^6+y^6+z^6)+x*y*z*(x^3+y^3+z^3)-3*(x^5*y+y^5*z+z^5*x)"`

**Lời giải mẫu** (đã kiểm: hiệu = 0; viết theo a, b, c):

```
2(a⁶+b⁶+c⁶) + abc(a³+b³+c³) − 3(a⁵b+b⁵c+c⁵a)
  = 1/21 · Σ_cyc (2bc² + 4b²c − abc − a²c − 5b³ − 2ab² + a²b + 2a³)²
  + 1/28 · (c³ − 6bc² + 3ac² + 3b²c + 6abc − 6a²c + b³ − 6ab² + 3a²b + a³)²
  + 1/84 · (7c³ − 2bc² − 9ac² − 9b²c + 12abc − 2a²c + 7b³ − 2ab² − 9a²b + 7a³)²
```

Đặc điểm: không multiplier, không trọng số; 5 bình phương (3 trong Σ_cyc + 2 bất biến vòng); mẫu số 21, 28, 84 (= 3·28).

**Điểm dấu bằng:** chỉ `x = y = z` (tìm số không thấy điểm nào khác).

**IneqSOS hiện tại:**
- Chế độ thường: PROVED 14.3 s, 9 bình phương, mẫu số tới `99801440051173177617957953280051125203897351405124960000`.
- `--cyc`: PROVED 13.5 s, 12 bình phương (3 bất biến + 3 nhóm Σ_cyc), hệ số như `1/295120972800`, `31069/57640815`.
- `--nice`: UNKNOWN sau 460 s. `--nice --cyc`: UNKNOWN sau 371 s.

**Nhận xét:** Không gian Gram của bậc 3 (10 đơn thức) có chiều lớn vì chỉ có một điểm dấu bằng; SDP trả về nghiệm phần trong (rank cao), làm tròn ra mẫu số lớn. Lời giải mẫu là một điểm rank thấp (rank 5) với hệ số nhỏ trên mặt biên của nón PSD.

---

## 3. Bài VMF — giải được, đẹp, nhưng dài hơn lời giải mẫu

**Đề:** a, b, c ≥ 0, a + b + c = 3. Chứng minh

```
(a² − bc + 4)(b² − ca + 4)(c² − ab + 4) − 64 − 4(a−b)²(b−c)²(c−a)² ≥ 0
```

Lệnh: `python sui-sos.py --vars "a,b,c" --cond "a>=0,b>=0,c>=0,a+b+c=3" --expr "(a^2-b*c+4)*(b^2-c*a+4)*(c^2-a*b+4)-64-4*(a-b)^2*(b-c)^2*(c-a)^2" --nice --schur`

**Lời giải mẫu** (đã kiểm: với F_h là F đồng bậc hóa bằng s = (a+b+c)/3, ta có `81·F_h = RHS` chính xác):

```
81·F_h = 4[(a+b−2c)(b+c−2a)(c+a−2b)]²
       + 15 · Σ_cyc ab(2a−b−c)²(2b−a−c)²
       + 27abc · [ 10·Σ a(a−b)(a−c)  +  Σ_cyc c(a−b)² ]
```

Đặc điểm: 1 + 3 + 3 = 7 bình phương cộng `270abc·Schur`; hệ số 4, 15, 27, 270.

**IneqSOS hiện tại:**
- `--nice`: PROVED 3.6 s, hệ số đẹp nhưng 27 bình phương (mẫu chung 81).
- `--nice --schur`: PROVED 6.0 s, 13 bình phương + `78abc·S1` (S1 = Schur). Đầu output:
  ```
  F = [ 78*(a)*(b)*(c)*(S1)
      + 55/4*(a)*(b)*(c)^2*(a + b - 2*c)^2 + 42*(a)*(b)*(c)^2*(a - b)^2
      + 17/4*(a)*(b)*(4*a^2 - 10*a*b + 3*a*c + 4*b^2 + 3*b*c - 4*c^2)^2 + ...
      + 3*(a - 2*b + c)^2*(a + b - 2*c)^2*(2*a - b - c)^2 + ... ] / (81)
  ```
- `--nice --schur --cyc`: PROVED 5.1 s, 22 bình phương (7 nhóm Σ_cyc + 1) + `78abc·S1`.

**Khoảng cách:** cùng dạng (abc·Schur + bình phương trọng ab, bc, ca + một bình phương tích ba nhân tử), nhưng IneqSOS dùng gần gấp đôi số bình phương. Bình phương `[(a+b−2c)(b+c−2a)(c+a−2b)]²` của mẫu có xuất hiện (hệ số 3 thay vì 4); phần còn lại bị tách nhỏ.

---

## Đối chứng: các bài IneqSOS đã ra đúng dạng lời giải mẫu

| Bài | Lời giải mẫu (đã kiểm) | IneqSOS |
|---|---|---|
| sqing: a,b,c ≥ 0, a+b+c = 6, `a/b+b/c+c/a+2abc ≥ ab+bc+ca+3` | `F = [Σ_cyc ab(ab−4ac+b²−3bc+2c²)² + (Σa²(b+c) − 15abc)²] / (216abc)` (đồng bậc hóa theo a+b+c=6) | ra đúng y, ~1.5 s |
| a,b,c ≥ 0: `4(a+b+c)³ ≥ 27(a²b+b²c+c²a+abc)` | `= 1/(6(a+b+c)) · Σ_cyc [18ab + (4a+b−2c)²](a−2b+c)²` | `--nice`, 0.9 s: `[Σ_cyc 6ab(a−2b+c)² + 1/2(a−2b+c)²(4a+b−2c)² + 3/2(ab−4ac−2b²+3bc+2c²)²] / (2(a+b+c))` — 5 bình phương, ít hơn mẫu (6) |

Bài p84 (`a,b,c>0, a+b+c=1: (a/b+b/c+c/a+9)(a²/b+b²/c+c²/a−8)+84 ≥ 0`) cũng có lời giải mẫu đẹp, nhưng ảnh lời giải không còn lưu nên không so được. IneqSOS giải bài này với hệ số đẹp trong ~100 s.

---

## Bối cảnh cho người brainstorm

Pipeline IneqSOS (thư mục `szl/`):
1. `problem_parser.py`, `preprocess.py`: đọc đề, tách phân thức, đồng bậc hóa theo ràng buộc kiểu `a+b+c=k`.
2. `zero_search.py`, `numeric_equality_points.py`: điểm dấu bằng (hữu tỉ chính xác + vô tỉ bằng số).
3. `column_generator.py`, `factor_candidates.py`, `conjugate_point_kernel.py`: từ điển cột `W·q²` (W = tích giả thiết, q từ kernel tại điểm dấu bằng + LLL).
4. `lp_feasibility.py`, `exact_phase_one.py`, `sos_solver.py`: LP chính xác theo tier 1–4.
5. `sdp_gram.py`, `exact_gram_rounding.py`, `gram_basis_reduction.py`, `symmetric_gram.py`: SDP (cvxpy/SCS) → làm tròn hữu tỉ → LDL chính xác; có khối đối xứng vòng.
6. `strategies.py`: multiplier `M = B + Σμ·m`, bổ đề (Schur), chia trường hợp, khử đẳng thức, tăng bậc, Bernstein.
7. `nice_solution.py`: chế độ đẹp (MILP mẫu số chia 720; `is_nice` nhận hữu tỉ có mẫu ≤ 1000, tử ≤ 100000).
8. `merge_same_weight_squares.py`, `presentation_polish.py`: gộp/pivot bình phương cùng trọng số sau khi đã có chứng chỉ.
9. `certificate.py`: bộ kiểm độc lập (khai triển chính xác); mọi kết quả đều phải qua đây.

Những gì cả ba bài cần mà hiện chưa có:
- Chọn **multiplier đơn giản** (`a+b+c`) thay vì multiplier do LP sinh ra có hệ số lớn.
- Tìm **ma trận Gram rank thấp, hệ số nhỏ** (điểm trên biên nón PSD) thay vì nghiệm phần trong của SDP rồi làm tròn.
- **Trọng số mới** ngoài tích giả thiết, ví dụ `bc(16a+7c)` ở p27.
- Với bài có Schur: ưu tiên ít bình phương khi đã có hạng tử `abc·Schur`.
