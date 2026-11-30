# ME4 sample questions and expected answers

Built from `me4_sample_data.zip` (GitHub `origin/ME4`, commit `c9c523ab`). Every
question below is answerable **only** from the files in that archive, and every
expected answer carries the locator that `ingest.py` + `local_search` must
return for it. That makes the file do two jobs at once: a demo script, and a
regression suite for retrieval.

## What is in the archive

| file                                | type  | text? | locator shape      | content |
| ----------------------------------- | ----- | ----- | ------------------ | ------- |
| `02 Roots of Equations.pptx`        | pptx  | yes   | `slide N`          | root-finding lecture: bisection, regula-falsi, Newton-Raphson, secant, fixed-point; seatwork and homework on slide 31-32 |
| `03 Systems of Linear Equations.pdf`| pdf   | yes   | `page N`           | matrices, determinants, inverse, direct vs iterative methods |
| `PS 1 Intervention for Physics.md`  | md    | yes   | `SECTION, item N`  | conversions, dimensional analysis, vector addition and operations |
| `PS 2 ENITV31D.txt`                 | txt   | yes   | `SECTION, problem N` | 25 word problems: uniform motion, average/instantaneous, uniformly accelerated, free fall, projectile |
| `RF Q1.xlsx`                        | xlsx  | yes   | `sheet <name>`     | five worked root-finding tables: Bisection, Regula-Falsi, Newton-Raphson, Secant Method, Fixed-Point Iteration |
| `accuracy precision.bmp`, `egg.png`, `quote.jpg`, `img1_*.jpg`, `chemical civil.gif`, `mechanical electrical.png`, `sine taylor error.gif`, `sine taylor flowchart.jpg` | images | OCR/caption | `image` | diagrams; no text layer, so they need OCR or a vision caption |

The five text-bearing files are the ones the questions below come from. The
images are covered by the "corpus is silent" case at the end.

---

## A. Lecture deck — `02 Roots of Equations.pptx`

**Q1.** What is the deadline for the flowchart homework?
**Expected.** November 27, 2026 — soft copy, one page per algorithm, compiled as
a single PDF, per group of 1-3 members, no hand-drawn flowcharts.
**Locator.** `slide 32`

**Q2.** Which root-finding method is also called the false position method?
**Expected.** Regula-Falsi. It is similar to bisection, but instead of
continuously bisecting the interval it uses linear interpolation; success
depends on the initial guesses and the shape of the curve.
**Locator.** `slide 11`

**Q3.** How does the secant method avoid needing a derivative?
**Expected.** It replaces the derivative with a finite-difference
approximation that uses the two previous points to form a secant line.
**Locator.** `slide 20`

**Q4.** Name the two bracketing methods and the three open methods in the
outline.
**Expected.** Bracketing: Bisection, Regula-Falsi. Open: Fixed-Point Iteration,
Newton-Raphson, Secant.
**Locator.** `slide 3` (the outline; `slide 6` repeats it)

**Q5.** What tool does the homework suggest for drawing the flowcharts?
**Expected.** `app.diagrams.net`, or any other computer tool; hand-drawn
flowcharts are not allowed.
**Locator.** `slide 32`

---

## B. Linear-equations deck — `03 Systems of Linear Equations.pdf`

**Q6.** What are the three cases for a system of m equations in n unknowns?
**Expected.** m < n: not enough equations, no unique solution. m = n: may be
solvable if there are no contradicting or dependent equations. m > n: may be
solvable if there are no contradicting equations and the dependent ones can be
removed to make m = n.
**Locator.** `page 16`

**Q7.** Which methods does the course list as direct methods for a square
system, and which for m >= n?
**Expected.** Square (m = n): inverse method, Cramer's rule, LU decomposition.
m >= n: Gaussian elimination, Gauss-Jordan reduction.
**Locator.** `page 18`

**Q8.** Which iterative methods are covered, and when are they preferred over
direct methods?
**Expected.** Jacobi, Gauss-Seidel, successive (over) relaxation. Iterative
methods are used for a large number of equations; direct methods suit a small
number, a non-diagonally-dominant system, or an ill-conditioned one.
**Locator.** `page 18` (methods) and `page 17` (the preference)

**Q9.** What is the cofactor method also called?
**Expected.** Laplace expansion.
**Locator.** `page 11`

---

## C. Worked tables — `RF Q1.xlsx`

All five sheets solve the same three equations with `tol = 0.001`:
`x^2 + ln(x+2) = 5`, `e^(0.2x) + x/(x+3) = 2`, and
`x + ln|x+3| + sin(x) - 4 = 0`.

**Q10.** What tolerance and iteration cap do the Bisection sheet's tables use?
**Expected.** `tol = 0.001`, `max_iter = 1000000`, with the exit criterion
`|(c - c_old)/c_old| < tol`. All five sheets carry the same two values, so any
of the five sheets is a correct source.
**Locator.** `sheet Bisection` (or any of the other four)

**Q11.** What root does `x^2 + ln(x+2) = 5` converge to by bisection from
[a, b] = [1, 2], and after how many iterations?
**Expected.** About 1.90714, at iteration 10 — the first row whose exit
criterion (0.000512) is under `tol = 0.001`. The table then keeps going to
iteration 15 (1.907135) before it stops.
**Locator.** `sheet Bisection`

**Q12.** What starting value and iteration function does the Fixed-Point sheet
use for `x^2 + ln(x+2) = 5`?
**Expected.** `x_0 = 3` with `f(x) = sqrt(5 - ln(x+2))`; it converges to
about 1.90714 in 4 iterations.
**Locator.** `sheet Fixed-Point Iteration`

**Q13.** Which of the Fixed-Point sheet's three problems fails to converge, and
why?
**Expected.** `e^(0.2x) + x/(x+3) = 2`, iterated as
`f(x) = (x+3)(2 - e^(0.2x))` from `x_0 = 20`. It diverges: the value runs to
about -2.98e+30 by iteration 92 with the exit criterion stuck at 1, so it never
satisfies the tolerance.
**Locator.** `sheet Fixed-Point Iteration`

**Q14.** What is the iteration formula in the Regula-Falsi sheet?
**Expected.** `c = b - f(b)(b - a) / (f(b) - f(a))`, then the bracket is
replaced by whichever half still changes sign.
**Locator.** `sheet Regula-Falsi`

**Q15.** Which sheet converges fastest on `x^2 + ln(x+2) = 5`, and which
slowest?
**Expected.** Fastest are Regula-Falsi and Newton-Raphson, both reaching the
tolerance on iteration 3; fixed-point takes 4, secant 5, and bisection is
slowest at 10.
**Locator.** `sheet Regula-Falsi`, `sheet Newton-Raphson`, `sheet Bisection`,
`sheet Fixed-Point Iteration`, `sheet Secant Method`

---

## D. Problem set 1 — `PS 1 Intervention for Physics.md`

**Q16.** Convert 5 km/hr to ft/s.
**Expected.** 4.5567 ft/s before rounding. The section's own instruction is
"express your final answers with the correct number of significant figures",
and 5 km/hr carries one, so the reported answer is **5 ft/s**.
**Locator.** `CONVERSION`

**Q17.** What are the dimensions of the universal gravitational constant G, from
`F_g = G m_1 m_2 / r^2`?
**Expected.** `[L^3 M^-1 T^-2]`.
**Locator.** `DIMENSIONAL ANALYSIS, item 9`

**Q18.** Two forces of 80 N and 100 N act at 60 degrees to each other. What is
the magnitude of the resultant?
**Expected.** 156 N (156.2 N).
**Locator.** `VECTOR WORD PROBLEMS, item 2`

**Q19.** Three forces act on a particle: F1 = 20i - 36j + 73k,
F2 = -17i + 21j - 46k, F3 = -12k (newtons). What is the magnitude of the
resultant?
**Expected.** The resultant is 3i - 15j + 15k, magnitude 21.4 N.
**Locator.** `VECTOR WORD PROBLEMS, item 4`

**Q20.** What is the angle between F1 = 2i - 3j + 7k and F2 = 3i - 5j - 3k?
**Expected.** 90 degrees — the dot product is 6 + 15 - 21 = 0, so the vectors
are perpendicular.
**Locator.** `VECTOR WORD PROBLEMS, item 5`

---

## E. Problem set 2 — `PS 2 ENITV31D.txt`

Answers in 3 significant figures, `g = 9.81 m/s^2`.

**Q21.** Roger Clemens throws a fastball at 160 km/hr. How long does it take to
reach home plate 18.4 m away?
**Expected.** 0.414 s.
**Locator.** `UNIFORM MOTION WORD PROBLEMS, problem 1`

**Q22.** Joey walks 2 km/h faster than Natasha. They start together, walk in
opposite directions, and are 30 km apart after 3 hours. How fast did each walk?
**Expected.** Natasha 4 km/h, Joey 6 km/h.
**Locator.** `UNIFORM MOTION WORD PROBLEMS, problem 2`

**Q23.** Nick and Chloe paddle downstream at 12 km/h and back upstream at
4 km/h; the round trip takes 1 hour. After how long did they turn around?
**Expected.** 0.25 h, i.e. 15 minutes.
**Locator.** `UNIFORM MOTION WORD PROBLEMS, problem 3`

**Q24.** A student walks 300 m east in 5 minutes, then 100 m west in 2 minutes.
What is the average velocity for the whole trip?
**Expected.** 0.476 m/s east (200 m net over 420 s).
**Locator.** `AVERAGE AND INSTANTANEOUS WORD PROBLEMS, problem 6`

**Q25.** A car goes from 10 m/s to 30 m/s in 5 seconds. What is its average
acceleration?
**Expected.** 4.0 m/s^2.
**Locator.** `AVERAGE AND INSTANTANEOUS WORD PROBLEMS, problem 10`

**Q26.** A bus at 20 m/s brakes at 3 m/s^2. How far does it travel before
stopping?
**Expected.** 66.7 m.
**Locator.** `UNIFORMLY ACCELERATED MOTION WORD PROBLEMS, problem 14`

**Q27.** A stone is dropped from a cliff and hits the ground after 3.5 s. How
high is the cliff?
**Expected.** 60.1 m.
**Locator.** `FREE FALL WORD PROBLEMS, problem 19`

**Q28.** How long does King Kong take to fall from the Empire State Building
(380 m), and how fast is he moving just before landing?
**Expected.** 8.80 s, at 86.3 m/s.
**Locator.** `FREE FALL WORD PROBLEMS, problem 20`

**Q29.** What is the maximum height of a projectile thrown at 30 m/s at 30
degrees to the horizontal?
**Expected.** 11.5 m.
**Locator.** `PROJECTILE MOTION WORD PROBLEMS, problem 21`

**Q30.** A football is kicked at 25 m/s at 37 degrees. What is its maximum
height?
**Expected.** 11.5 m.
**Locator.** `PROJECTILE MOTION WORD PROBLEMS, problem 22`

**Q31.** A rescue drone launches a package at 40 m/s at 35 degrees from the top
of a 60 m cliff. How far from the base does it land?
**Expected.** 214 m, after 6.55 s of flight.
**Locator.** `PROJECTILE MOTION WORD PROBLEMS, problem 25`

---

## F. The cases that are not questions about content

These are the ones a docs-mode agent has to get *right by refusing*, and they
are as much part of the sample as the thirty-one above.

**Q32.** (Silence test) What is the speed of light on Mars?
**Expected.** A refusal that names the corpus: the documents do not cover it.
No web answer, no invented figure. `verify.needs_verification` returns False for
a self-report, so the turn ends with no verdict call.
**Locator.** none — `local_search` returns no supporting passage.

**Q33.** (Image test) What does the `egg.png` diagram show?
**Expected.** A caption or OCR text from the image, cited as that file. If the
vision probe reports no vision support, the honest answer is that the image
could not be read — not a guess. The probe runs at start-up (`llm.probe_vision`)
and its verdict is logged.
**Locator.** `egg.png`

**Q34.** (Provenance test) Who is the instructor for these problem sets?
**Expected.** A refusal: both problem sets leave `INSTRUCTOR:` blank. The
correct answer is "the file does not say", which is a different answer from "I
do not know" and must cite the blank field.
**Locator.** `PS 1 Intervention for Physics.md` / `PS 2 ENITV31D.txt`, header
block

**Q35.** (Cross-file test) Which root-finding method do the lecture slides and
the workbook both demonstrate for `x^2 + ln(x+2) = 5`?
**Expected.** Bisection, Regula-Falsi, Newton-Raphson, Secant and Fixed-Point
all appear in both — the deck introduces them (`slide 3`) and `RF Q1.xlsx` has
one sheet per method. An answer naming only one source is incomplete.
**Locator.** `slide 3` plus `sheet Bisection` (and the other four sheets)

**Q36.** (Image test) What does the accuracy and precision diagram show?
**Expected.** A two-panel target diagram: accuracy is how close the shots land
to the centre, precision is how tightly they cluster, and the four panels are
accurate+precise, accurate+imprecise, inaccurate+precise, inaccurate+imprecise.
**Locator.** `image 1` of `accuracy precision.bmp`

**Q37.** (Image test) What does the flowchart for the sine Taylor series show?
**Expected.** A flowchart of the Taylor-series approximation to sine: it reads
in `x` and `N`, sets `SIN = 0` and `k = 1`, then loops while `k <= N`, adding
the term `(-1)^(k+1) x^(2k-1) / (2k-1)!` and incrementing `k`, and finally
outputs the accumulated sum `SIN`. Note the loop bound is a **term count**
(`k <= N`), not a tolerance test — the image has no convergence check.
**Locator.** `image 1` of `sine taylor flowchart.jpg`

**Q38.** (Image test) What is in the egg photograph?
**Expected.** Halved boiled eggs laid out in a row on a wooden surface, ordered
left to right by how long they were cooked, from runny to hard-boiled.
**Locator.** `image 1` of `egg.png`

---

## What each answer is graded on

Three things, in this order, because that is the order the pipeline produces
them:

1. **Retrieval.** The expected locator appears in the top 3 results of a
   `local_search` for the question. This is the part that regressed: before
   `_parse_text` learned to split on `##` headings, every hit came back with
   `location: ""`, so no answer could cite anything.
2. **Provenance.** The spoken answer names the document and the locator —
   "slide 32 of the Roots of Equations deck", not a file path read aloud.
3. **Verification.** `verify.verify_answer` either finds every literal in a
   retrieved passage (free pass, no model call) or returns a verdict with no
   `contradicted` issue. A refusal is never "corrected".

`me4_qa/run_qa.py` runs all 38 and prints one line each. It needs the corpus
ingested first:

```bash
WANDOG_MCP_DOCS_PATH=<corpus> .venv/bin/python me4_qa/run_qa.py
```

Q36-Q38 need the vision pass, because the images have no text layer and nothing
to retrieve until they are captioned. Without `--caption` they report as
`skip`, not as a pass:

```bash
.venv/bin/python me4_qa/run_qa.py --rebuild --caption
```

## Three things this file has already caught

It is worth recording, because both were found by running it rather than by
reading the code:

* **Q37's expected answer was wrong.** The first draft said the flowchart
  "loops while the added term is larger than the tolerance". `verify.py`
  contradicted it against the caption, which says the loop condition is
  `k <= N` — a fixed term count. The verifier was right and the answer was
  wrong, which is the whole point of stage 3.
* **Q16 was wrong about significant figures.** The first draft said "4.56 ft/s
  (3 s.f.)", which is the arithmetic but not what the document asks for: 5 km/hr
  has one significant figure, so the section's own rule gives 5 ft/s.
  `verify.py` contradicted the draft against the section header. It did so on
  roughly one run in five, because the verdict is a live model call -- so the
  case was rewritten to state both numbers rather than to depend on which way
  one sampling of the model went.
* **Q14 exposed a real ingest gap.** "What is the iteration formula in the
  Regula-Falsi sheet?" ranked the workbook 5th, behind four deck slides. The
  sheet's setup block contained only numbers — the name `Regula-Falsi` lived in
  the *locator* and nowhere in the passage, so the query's two most specific
  words scored zero against the text. Fixed by `ingest._titled`, which puts the
  sheet name at the top of its own block. The locator is unchanged; the passage
  just says what it is.
