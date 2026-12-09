# Evaluation results (2026-12-09 23:38:00)

Questions: 26 | LLM: hf:Qwen/Qwen3-1.7B | embedding: sentence-transformers/all-MiniLM-L6-v2 | retrieval: hybrid top_k=5

| Metric | direct_llm | traditional_rag | agentic_rag |
|---|---|---|---|
| Correctness (mean) | 0.19 | 0.70 | 0.57 |
|   - answerable | 0.00 | 1.00 | 1.00 |
|   - multi_document | 0.17 | 0.61 | 0.39 |
|   - follow_up | 0.25 | 0.62 | 0.38 |
|   - ambiguous | 0.33 | 0.00 | 0.00 |
|   - unanswerable | 0.50 | 0.75 | 0.50 |
| Citation validity | N/A | 1.00 | 1.00 |
| Claim support (lexical proxy) | N/A | 0.87 | 0.96 |
| Source precision | N/A | 0.74 | 0.79 |
| Retrieval recall | N/A | 0.87 | 1.00 |
| Failed runs | 0 | 0 | 3 |
| Latency s (mean) | 10.62 | 23.80 | 134.43 |
| LLM calls (mean) | 1.00 | 1.00 | 6.08 |
| Agent calls (mean) | 1.00 | 2.00 | 8.96 |
| Retrieval rounds (mean) | 0.00 | 1.00 | 1.39 |
| Prompt tokens (mean) | 73.23 | 1099.19 | 4625.85 |
| Completion tokens (mean) | 48.00 | 72.08 | 467.35 |

## Failed cases (first 10 per system)

### direct_llm
- **q01** (answerable) How many credit hours must an undergraduate complete to graduate from NVU?  
  expected: An undergraduate must successfully complete 132 credit hours to graduate.  
  got (answered): The University of Nevada, Las Vegas (NVU) requires students to complete a minimum of 120 credit hours to graduate. This typically includes a combination of core requirements, major requirements, and elective courses. The exact number may vary slightly depending on the specific program and any except
- **q02** (answerable) How late can a student arrive at an exam and still be allowed to enter the room?  
  expected: A late student may enter up to 30 minutes after the exam starts, without extra time. After that, entry is refused.  
  got (answered): The answer depends on the specific policies of the institution or exam center. If you do not know the answer, please clarify the context or provide more details.
- **q03** (answerable) How many books can an undergraduate student borrow from the library, and for how long?  
  expected: Undergraduate students may borrow up to 10 books for 21 days.  
  got (answered): An undergraduate student can typically borrow up to 6 books from most libraries, with a maximum of 5 books per week. The borrowing period is usually 28 days for most books, though this can vary by library.
- **q04** (answerable) What is the minimum length of an NVU account password?  
  expected: Passwords must contain at least 12 characters (and must be changed every 180 days).  
  got (answered): The minimum length of an NVU account password is not specified in the provided information.
- **q05** (answerable) How many free counseling sessions does a student get each semester?  
  expected: Students get 6 free individual counseling sessions per semester, each lasting 50 minutes.  
  got (answered): The number of free counseling sessions a student gets each semester can vary by institution, so it is best to check with the specific school or university for accurate information.
- **q06** (answerable) What is the application deadline for student housing in the fall semester?  
  expected: The housing application deadline for the fall semester is 1 August.  
  got (answered): The application deadline for student housing in the fall semester typically varies by university, but it is usually around mid-February to early March. For precise information, please check the specific university's housing office or website.
- **q07** (answerable) How long must the required internship last?  
  expected: The internship lasts a minimum of 8 weeks of full-time work, which is at least 320 hours.  
  got (answered): The required internship duration varies by program and institution. It is typically specified in the program's guidelines or by the employer. If you need the exact duration, please check the specific program's requirements.
- **q08** (answerable) What SimCheck similarity score causes coursework to be referred to the instructor for review?  
  expected: A similarity score above 25% is referred to the instructor for review.  
  got (answered): The SimCheck similarity score that causes coursework to be referred to the instructor for review is typically when the similarity score exceeds a certain threshold, such as 30% or 40%, depending on the institution's policies. If you need the exact threshold, please clarify.
- **q09** (answerable) How long does an expedited ethics review by the Research Ethics Committee take?  
  expected: An expedited review receives a decision within 10 working days.  
  got (answered): The duration of an expedited ethics review by the Research Ethics Committee can vary, but it typically takes a few days to a couple of weeks, depending on the complexity of the review and the workload of the committee. It is often faster than a standard review but still requires thorough evaluation.
- **q10** (multi_document) If a student holds the 50% Academic Excellence Scholarship and registers for 15 credit hours, how much tuition do they still have to pay?  
  expected: Undergraduate tuition is 3,500 EGP per credit hour, so 15 credit hours cost 52,500 EGP; the 50% scholarship halves the tuition, leaving 26,250 EGP (the scholarship does not cover the student services fee or lab fees).  
  got (answered): The 50% Academic Excellence Scholarship typically reduces tuition by 50%, so the student would pay half of the tuition fee. If the total tuition is, for example, $1000, they would pay $500. However, the exact amount depends on the institution's tuition structure and the specific scholarship terms. I

### traditional_rag
- **q10** (multi_document) If a student holds the 50% Academic Excellence Scholarship and registers for 15 credit hours, how much tuition do they still have to pay?  
  expected: Undergraduate tuition is 3,500 EGP per credit hour, so 15 credit hours cost 52,500 EGP; the 50% scholarship halves the tuition, leaving 26,250 EGP (the scholarship does not cover the student services fee or lab fees).  
  got (answered): The Academic Excellence Scholarship reduces tuition by 50% if the student has a CGPA of 3.7 or higher and completes at least 15 credit hours. The student registers for 15 credit hours, so the tuition is 52,500 EGP. The calculation is: 52,500 EGP × 50% = 26,250 EGP. 

The student still has to pay 26,
- **q11** (multi_document) I was sick and saw a private doctor. What do I need to do for my absences to be excused, and by when?  
  expected: The outside doctor's report must be validated by the NVU Health Center within 2 working days of the visit, and the stamped certificate must be submitted to the Office of Student Affairs within 5 working days of returning to class.  
  got (answered): To obtain excused absences, you must submit supporting documents to the Office of Student Affairs within 5 working days of returning to class. Accepted reasons include illness with a stamped medical certificate, death of a first-degree relative, or an official university activity with a letter from 
- **q13** (multi_document) What is the maximum credit load for a full-time master's student per semester, and how much tuition do they pay per credit hour?  
  expected: A full-time graduate student registers for 9 to 12 credit hours per semester, and graduate tuition is 5,000 EGP per credit hour.  
  got (answered): The maximum credit load for a full-time master's student per semester is 18 credit hours [1]. A full-time master's student pays tuition per credit hour based on their CGPA, with the amount varying depending on the CGPA [2]. The calculation for the tuition per credit hour is not provided in the data.
- **q15** (multi_document) I think my final exam grade is wrong. What should I do first, and who do I then appeal to?  
  expected: First view the marked final exam script at the department office within 5 working days after grades are published; then submit a written grade appeal to the Department Chair within 10 working days of publication.  
  got (answered): The first step is to view the marked script [1], then submit a written grade appeal to the Department Chair [2] within 10 working days after the grades are published. If dissatisfied with the Department Chair's decision, the student may appeal to the Faculty Appeals Committee [2] within 5 working da
- **q18** (follow_up) How many times can I renew it?  
  expected: Each loan can be renewed twice through NVU Connect, unless another reader has reserved the book.  
  got (answered): 1. The number of times a student can renew a scholarship is limited to 8 regular semesters [1]. 
2. A student on academic probation may not hold an office in a student club or be eligible for study abroad [2]. 
3. A student who raises the semester GPA above 2.0 but whose CGPA remains below 2.0 stays
- **q19** (follow_up) How much is the deposit for that, and do I get it back?  
  expected: The housing deposit is 2,000 EGP. It is refundable and is returned within 30 days after check-out, minus the cost of any damage.  
  got (answered): The deposit for the course is 3,000 EGP, and it is returned if the student cancels before the first day of classes. [1][2] 
The deposit is not returned if the student does not enroll. [2] 
The deposit is not refundable once the semester has started. [3]
- **q20** (ambiguous) What is the deadline?  
  expected: Which deadline do you mean, for example admission applications, course registration, housing applications, graduation applications or study abroad?  
  got (answered): The deadline for the fall semester is 15 July [1], and the deadline for the spring semester is 15 December [1]. The graduation fee is 1,500 EGP [2].
- **q21** (ambiguous) How many credits do I need?  
  expected: Do you mean the credits needed to graduate, the credit load allowed per semester, or the credits for a master's degree?  
  got (answered): 1. The cumulative GPA (CGPA) is calculated by dividing the total credit hours earned by the credit hours attempted in each semester [1]. 
2. A student with a CGPA of 2.0 or higher is in good standing, and those with a CGPA below 2.0 are placed on academic probation [1]. 
3. The maximum credit load f
- **q22** (ambiguous) How long do I have to appeal?  
  expected: What are you appealing: a grade, an academic dismissal, an academic integrity decision, or a disciplinary decision?  
  got (answered): The appeal process for academic misconduct involves appealing to the Vice President for Academic Affairs within 7 working days of receiving the committee's decision [1][2]. For grade appeals, the student may appeal to the Vice President for Student Affairs within 7 working days [3][4]. The appeal fo
- **q25** (unanswerable) How can I try out for the university football team?  
  expected: The documents do not contain this information.  
  got (answered): To try out for the university football team, you must meet the eligibility criteria and submit the required documents through the online admissions portal. The deadline for the fall semester is 15 July and the deadline for the spring semester is 15 December. The application fee is 500 EGP, and you m

### agentic_rag
- **q10** (multi_document) If a student holds the 50% Academic Excellence Scholarship and registers for 15 credit hours, how much tuition do they still have to pay?  
  expected: Undergraduate tuition is 3,500 EGP per credit hour, so 15 credit hours cost 52,500 EGP; the 50% scholarship halves the tuition, leaving 26,250 EGP (the scholarship does not cover the student services fee or lab fees).  
  got (answered): The Academic Excellence Scholarship reduces tuition by 50% if the student has a CGPA of 3.7 or higher. The student is registering for 15 credit hours, so the total tuition is 15 × 5,000 EGP = 75,000 EGP. The scholarship reduces this by 50%, so the remaining tuition is 75,000 EGP × 50% = 37,500 EGP. 
- **q11** (multi_document) I was sick and saw a private doctor. What do I need to do for my absences to be excused, and by when?  
  expected: The outside doctor's report must be validated by the NVU Health Center within 2 working days of the visit, and the stamped certificate must be submitted to the Office of Student Affairs within 5 working days of returning to class.  
  got (answered): To obtain excused absences, you must submit a supporting document to the Office of Student Affairs within 5 working days of returning to class. Accepted reasons include illness with a stamped medical certificate, death of a first-degree relative, or an official university activity with a letter from
- **q12** (multi_document) How many of the credit hours required for graduation are major courses, and how many credit hours is the internship worth?  
  expected: The major accounts for 84 of the 132 required credit hours (including the internship and capstone), and the internship course INT 400 is worth 3 credit hours.  
  got (insufficient_evidence): The available documents do not contain enough information to answer this question reliably. Missing: The question 'How many credit hours is the internship worth?' is not addressed in the provided evidence..
- **q14** (multi_document) If I go on a study-abroad exchange, how much tuition per credit hour do I pay and how many credit hours can I transfer back per semester?  
  expected: Exchange students pay NVU tuition at the usual undergraduate rate of 3,500 EGP per credit hour, and a maximum of 18 credit hours can be transferred to NVU for each semester abroad.  
  got (insufficient_evidence): The available documents do not contain enough information to answer this question reliably. Missing: The question 'How many credit hours can I transfer back per semester?' is not fully addressed in the provided evidence.; The question 'What is the process for transferring credit hours when studying 
- **q15** (multi_document) I think my final exam grade is wrong. What should I do first, and who do I then appeal to?  
  expected: First view the marked final exam script at the department office within 5 working days after grades are published; then submit a written grade appeal to the Department Chair within 10 working days of publication.  
  got (answered): To appeal a final exam grade, the student should first view the marked script [1]. If the grade is incorrect, they then submit a written grade appeal to the Department Chair [2]. If the Department Chair does not resolve the issue, the student may appeal to the Faculty Appeals Committee [3].
- **q17** (follow_up) And for graduate students?  
  expected: A graduate student must keep a CGPA of at least 3.0 to stay in good standing; below 3.0 they are placed on graduate probation.  
  got (answered): The CGPA required to stay out of academic probation is 2.0 [1].
- **q18** (follow_up) How many times can I renew it?  
  expected: Each loan can be renewed twice through NVU Connect, unless another reader has reserved the book.  
  got (failed): The grader step failed: Covered question needs evidence and no missing information.
- **q19** (follow_up) How much is the deposit for that, and do I get it back?  
  expected: The housing deposit is 2,000 EGP. It is refundable and is returned within 30 days after check-out, minus the cost of any damage.  
  got (answered): The deposit amount for admission is 3,000 EGP, and it is not returned if the student does not enroll. The deposit is refunded if the student cancels before the first day of classes, except for the 3,000 EGP deposit. The fee for late registration is 300 EGP. [1][2]
- **q20** (ambiguous) What is the deadline?  
  expected: Which deadline do you mean, for example admission applications, course registration, housing applications, graduation applications or study abroad?  
  got (answered): The deadline for the fall semester is 15 July [1][2]. The deadline for the spring semester is 15 December [1][2].
- **q21** (ambiguous) How many credits do I need?  
  expected: Do you mean the credits needed to graduate, the credit load allowed per semester, or the credits for a master's degree?  
  got (answered): The standard load is 12 to 18 credit hours per semester [1]. A student must carry at least 12 credit hours to hold full-time status [1]. The maximum load in the summer semester is 9 credit hours [1].
