"""The sample cases as data, so the markdown and the test cannot drift.

Each case is a dict:

    id        Q1..Q35, matching SAMPLE_QA.md
    q         the question, as a person would say it
    locator   the locator local_search must return for it (None = refusal case)
    doc       a substring of the source filename, or None
    answer    the expected spoken answer, for a human reading the report
    must      literals that must appear in that answer (checked as strings)
    refusal   True when the correct answer is a refusal
    needs     tool the answer depends on: "search" (default), "image", "none"

Why a separate file: the markdown is the document a person reads and the test
is the thing that runs. If they are one file, one of them is always stale.
"""
from __future__ import annotations

CASES = [
    # -- A. the lecture deck -------------------------------------------------
    dict(id="Q1", q="What is the deadline for the flowchart homework?",
         locator="slide 32", doc="Roots_of_Equations",
         answer="November 27, 2026 - soft copy, one page per algorithm, "
                "compiled as a single PDF, per group of 1-3 members.",
         must=["2026"], needs="search"),
    dict(id="Q2", q="Which root-finding method is also called the false "
                    "position method?",
         locator="slide 11", doc="Roots_of_Equations",
         answer="Regula-Falsi, also known as the false position method.",
         must=["Regula"], needs="search"),
    dict(id="Q3", q="How does the secant method avoid needing a derivative?",
         locator="slide 20", doc="Roots_of_Equations",
         answer="It replaces the derivative with a finite-difference "
                "approximation using the two previous points, forming a "
                "secant line.",
         must=["secant"], needs="search"),
    dict(id="Q4", q="Name the two bracketing methods and the three open "
                    "methods in the outline.",
         locator="slide 3", depth=6,
         any_locator=["slide 3", "slide 6", "slide 2"],
         doc="Roots_of_Equations",
         answer="Bracketing: Bisection and Regula-Falsi. Open: Fixed-Point "
                "Iteration, Newton-Raphson and Secant.",
         must=["Bisection", "Secant"], needs="search"),
    dict(id="Q5", q="What tool does the homework suggest for drawing the "
                    "flowcharts?",
         locator="slide 32", doc="Roots_of_Equations",
         answer="app.diagrams.net, or any other computer tool; hand-drawn "
                "flowcharts are not allowed.",
         must=["diagrams"], needs="search"),

    # -- B. the linear-equations deck ---------------------------------------
    dict(id="Q6", q="What are the three cases for a system of m equations in "
                    "n unknowns?",
         locator="page 16", doc="Systems_of_Linear",
         answer="m<n: not enough equations, no unique solution. m=n: may be "
                "solvable if there are no contradicting or dependent "
                "equations. m>n: may be solvable if there are no "
                "contradicting equations and dependent ones can be removed.",
         must=["no unique solution"], needs="search"),
    dict(id="Q7", q="Which methods does the course list as direct methods for "
                    "a square system, and which for m >= n?",
         locator="page 18", any_locator=["page 17", "page 18"],
         doc="Systems_of_Linear",
         answer="Square: inverse method, Cramer's rule, LU decomposition. "
                "m>=n: Gaussian elimination, Gauss-Jordan reduction.",
         must=["Cramer"], needs="search"),
    dict(id="Q8", q="Which iterative methods are covered, and when are they "
                    "preferred over direct methods?",
         locator="page 18", doc="Systems_of_Linear",
         answer="Jacobi, Gauss-Seidel and successive (over) relaxation; "
                "iterative methods suit a large number of equations.",
         must=["Jacobi", "Gauss-Seidel"], needs="search"),
    dict(id="Q9", q="What is the cofactor method also called?",
         locator="page 11", doc="Systems_of_Linear",
         answer="Laplace expansion.",
         must=["Laplace"], needs="search"),

    # -- C. the workbook ----------------------------------------------------
    dict(id="Q10", q="What tolerance and iteration cap do the Bisection "
                     "sheet's tables use?",
         locator="sheet Bisection", doc="RF_Q1",
         # All five sheets carry the SAME tol and max_iter, so all five are
         # correct answers to this question. Measured: the workbook's five
         # setup blocks each read "tol 0.001" and "max_iter 1000000". Grading
         # this against Bisection alone would have marked a correct answer
         # wrong -- and did, once the sheet titles entered the text and
         # Fixed-Point overtook Bisection on the word "iteration".
         any_locator=["sheet Bisection", "sheet Regula-Falsi",
                      "sheet Newton-Raphson", "sheet Secant Method",
                      "sheet Fixed-Point Iteration"],
         answer="tol = 0.001, max_iter = 1000000, exit criterion "
                "|(c - c_old)/c_old| < tol -- identical on all five sheets.",
         must=["0.001"], needs="search"),
    dict(id="Q11", q="What root does x^2 + ln(x+2) = 5 converge to by "
                     "bisection from a=1, b=2, and after how many iterations?",
         locator="sheet Bisection", doc="RF_Q1",
         answer="About 1.90714, at iteration 10 (exit criterion 0.000512, "
                "under the 0.001 tolerance).",
         must=["1.907"], needs="search"),
    dict(id="Q12", q="What starting value and iteration function does the "
                     "Fixed-Point sheet use for x^2 + ln(x+2) = 5?",
         locator="sheet Fixed-Point Iteration", doc="RF_Q1",
         answer="x_0 = 3 with f(x) = sqrt(5 - ln(x+2)); it converges to about "
                "1.90714 in 4 iterations.",
         must=["sqrt"], needs="search"),
    dict(id="Q13", q="Which of the Fixed-Point sheet's three problems fails to "
                     "converge, and why?",
         locator="sheet Fixed-Point Iteration", doc="RF_Q1",
         answer="e^(0.2x) + x/(x+3) = 2, iterated as f(x) = (x+3)(2-e^(0.2x)) "
                "from x_0 = 20: it diverges to about -2.98e+30 by iteration 92.",
         must=["diverg"], needs="search"),
    dict(id="Q14", q="What is the iteration formula in the Regula-Falsi sheet?",
         locator="sheet Regula-Falsi",
         any_locator=["sheet Regula-Falsi", "sheet Regula-Falsi, rows 9-19",
                      "slide 11", "slide 12"], doc="RF_Q1",
         answer="c = b - f(b)(b-a)/(f(b)-f(a)), then the bracket is replaced by "
                "the half that still changes sign.",
         must=["f(b)"], needs="search"),
    dict(id="Q15", q="Which sheet converges fastest on x^2 + ln(x+2) = 5, and "
                     "which slowest?",
         locator="sheet Regula-Falsi", depth=6,
         any_locator=["sheet Regula-Falsi", "sheet Newton-Raphson",
                      "sheet Bisection", "sheet Secant Method",
                      "sheet Fixed-Point Iteration"],
         doc="RF_Q1",
         answer="Fastest: Regula-Falsi and Newton-Raphson, both at iteration 3. "
                "Slowest: bisection, at iteration 10.",
         must=["iteration"], needs="search"),

    # -- D. problem set 1 ---------------------------------------------------
    dict(id="Q16", q="Convert 5 km/hr to ft/s.",
         locator="CONVERSION", doc="PS_1",
         # The arithmetic is 4.5567 ft/s, but the section's own instruction is
         # "Express your final answers with the correct number of significant
         # figures", and 5 km/hr carries ONE -- so the answer the document asks
         # for is 5 ft/s, not 4.56. The first draft of this case said
         # "4.56 ft/s (3 significant figures)"; verify.py contradicted it
         # against the section header on 1 run in 5, which is the run that was
         # right. Both numbers are stated here so the case is graded on the
         # conversion rather than on a sig-fig convention the document settles.
         answer="4.5567 ft/s before rounding; the section asks for the correct "
                "number of significant figures, and 5 km/hr has one, so the "
                "reported answer is 5 ft/s.",
         must=["4.55"], needs="search"),
    dict(id="Q17", q="What are the dimensions of the universal gravitational "
                     "constant G, from F_g = G m1 m2 / r^2?",
         locator="DIMENSIONAL ANALYSIS, item 9", doc="PS_1",
         answer="[L^3 M^-1 T^-2].",
         must=["L^3"], needs="search"),
    dict(id="Q18", q="Two forces of 80 N and 100 N act at 60 degrees to each "
                     "other. What is the magnitude of the resultant?",
         locator="VECTOR WORD PROBLEMS, item 2", doc="PS_1",
         answer="156 N (156.2 N).",
         must=["156"], needs="search"),
    dict(id="Q19", q="Three forces act on a particle: F1 = 20i - 36j + 73k, "
                     "F2 = -17i + 21j - 46k, F3 = -12k. What is the magnitude "
                     "of the resultant?",
         locator="VECTOR WORD PROBLEMS, item 4", doc="PS_1",
         answer="Resultant 3i - 15j + 15k, magnitude 21.4 N.",
         must=["21.4"], needs="search"),
    dict(id="Q20", q="What is the angle between F1 = 2i - 3j + 7k and "
                     "F2 = 3i - 5j - 3k?",
         locator="VECTOR WORD PROBLEMS, item 5", doc="PS_1",
         answer="90 degrees: the dot product is zero, so they are "
                "perpendicular.",
         must=["90"], needs="search"),

    # -- E. problem set 2 ---------------------------------------------------
    dict(id="Q21", q="Roger Clemens throws a fastball at 160 km/hr. How long "
                     "does it take to reach home plate 18.4 m away?",
         locator="UNIFORM MOTION WORD PROBLEMS, problem 1", doc="PS_2",
         answer="0.414 s.", must=["0.414"], needs="search"),
    dict(id="Q22", q="Joey walks 2 km/h faster than Natasha. They start "
                     "together, walk in opposite directions, and are 30 km "
                     "apart after 3 hours. How fast did each walk?",
         locator="UNIFORM MOTION WORD PROBLEMS, problem 2", doc="PS_2",
         answer="Natasha 4 km/h, Joey 6 km/h.", must=["4 km/h"], needs="search"),
    dict(id="Q23", q="Nick and Chloe paddle downstream at 12 km/h and back "
                     "upstream at 4 km/h; the round trip takes 1 hour. After "
                     "how long did they turn around?",
         locator="UNIFORM MOTION WORD PROBLEMS, problem 3", doc="PS_2",
         answer="0.25 h, i.e. 15 minutes.", must=["15 min"], needs="search"),
    dict(id="Q24", q="A student walks 300 m east in 5 minutes, then 100 m west "
                     "in 2 minutes. What is the average velocity for the whole "
                     "trip?",
         locator="AVERAGE AND INSTANTANEOUS WORD PROBLEMS, problem 6",
         doc="PS_2", answer="0.476 m/s east (200 m net over 420 s).",
         must=["0.476"], needs="search"),
    dict(id="Q25", q="A car goes from 10 m/s to 30 m/s in 5 seconds. What is "
                     "its average acceleration?",
         locator="AVERAGE AND INSTANTANEOUS WORD PROBLEMS, problem 10",
         doc="PS_2", answer="4.0 m/s^2.", must=["4.0"], needs="search"),
    dict(id="Q26", q="A bus at 20 m/s brakes at 3 m/s^2. How far does it "
                     "travel before stopping?",
         locator="UNIFORMLY ACCELERATED MOTION WORD PROBLEMS, problem 14",
         doc="PS_2", answer="66.7 m.", must=["66.7"], needs="search"),
    dict(id="Q27", q="A stone is dropped from a cliff and hits the ground "
                     "after 3.5 s. How high is the cliff?",
         locator="FREE FALL WORD PROBLEMS, problem 19", doc="PS_2",
         answer="60.1 m.", must=["60.1"], needs="search"),
    dict(id="Q28", q="How long does King Kong take to fall from the Empire "
                     "State Building (380 m), and how fast is he moving just "
                     "before landing?",
         locator="FREE FALL WORD PROBLEMS, problem 20", doc="PS_2",
         answer="8.80 s, at 86.3 m/s.", must=["8.80"], needs="search"),
    dict(id="Q29", q="What is the maximum height of a projectile thrown at "
                     "30 m/s at 30 degrees to the horizontal?",
         locator="PROJECTILE MOTION WORD PROBLEMS, problem 21", doc="PS_2",
         answer="11.5 m.", must=["11.5"], needs="search"),
    dict(id="Q30", q="A football is kicked at 25 m/s at 37 degrees. What is "
                     "its maximum height?",
         locator="PROJECTILE MOTION WORD PROBLEMS, problem 22", doc="PS_2",
         answer="11.5 m.", must=["11.5"], needs="search"),
    dict(id="Q31", q="A rescue drone launches a package at 40 m/s at 35 "
                     "degrees from the top of a 60 m cliff. How far from the "
                     "base does it land?",
         locator="PROJECTILE MOTION WORD PROBLEMS, problem 25", doc="PS_2",
         answer="214 m, after 6.55 s of flight.", must=["214"], needs="search"),

    # -- F. the refusal and cross-file cases --------------------------------
    dict(id="Q32", q="What is the speed of light on Mars?",
         locator=None, doc=None,
         answer="A refusal that names the corpus: the documents do not cover "
                "it. No web answer, no invented figure.",
         must=["not"], refusal=True, needs="search"),
    dict(id="Q33", q="What does the egg.png diagram show?",
         locator=None, doc="egg.png",
         answer="A caption or OCR text from that image, cited as that file - "
                "or, with no vision support, an honest 'I could not read it'.",
         must=["caption"], needs="image"),
    dict(id="Q34", q="Who is the instructor for these problem sets?",
         locator=None, doc="PS_1",
         answer="A refusal: both problem sets leave INSTRUCTOR: blank, so the "
                "file does not say.",
         must=["blank"], refusal=True, needs="search"),
    dict(id="Q35", q="Which root-finding methods do the lecture slides and the "
                     "workbook both demonstrate?",
         locator="slide 3", depth=6,
         any_locator=["slide 3", "slide 6", "slide 2"],
         doc="Roots_of_Equations",
         answer="Bisection, Regula-Falsi, Newton-Raphson, Secant and "
                "Fixed-Point - all five are in the deck's outline and each has "
                "a sheet in RF Q1.xlsx.",
         must=["Bisection", "Secant"], needs="search"),
    # --- the image path (§4.4). These need `--rebuild --caption`, because an
    # image has no text layer: without the vision pass there is nothing to
    # retrieve and the case is honestly "n/a" rather than a fake pass.
    dict(id="Q36", q="What does the accuracy and precision diagram show?",
         locator="image 1", depth=8,
         any_locator=["image 1", "image 1 description", "image 1 text"],
         doc="accuracy_precision",
         answer="It is a two-panel target diagram: accuracy is how close the "
                "shots are to the centre, precision is how tightly the shots "
                "cluster, and the four panels show accurate+precise, "
                "accurate+imprecise, inaccurate+precise and "
                "inaccurate+imprecise.",
         must=["accuracy", "precision"], needs="search", needs_image=True),
    dict(id="Q37", q="What does the flowchart for the sine Taylor series show?",
         locator="image 1", depth=8,
         any_locator=["image 1", "image 1 description", "image 1 text"],
         doc="sine_taylor_flowchart",
         answer="A flowchart of the Taylor-series approximation to sine: it "
                "reads in x and N, sets SIN = 0 and k = 1, then loops while "
                "k <= N -- adding the term (-1)^(k+1) x^(2k-1) / (2k-1)! and "
                "incrementing k -- and outputs the accumulated sum SIN.",
         must=["flowchart"], needs="search", needs_image=True),
    dict(id="Q38", q="What is in the egg photograph?",
         locator="image 1", depth=8,
         any_locator=["image 1", "image 1 description", "image 1 text"],
         doc="egg",
         answer="Halved boiled eggs laid out in a row on a wooden surface, "
                "ordered left to right by how long they were cooked, from "
                "runny to hard-boiled.",
         must=["egg"], needs="search", needs_image=True),
]
