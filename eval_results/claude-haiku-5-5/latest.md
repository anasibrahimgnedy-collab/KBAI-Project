# Evaluation results (2026-12-10 00:12:13)

Questions: 26 | LLM: anthropic:claude-haiku-5-5 | embedding: sentence-transformers/all-MiniLM-L6-v2 | retrieval: hybrid top_k=5

| Metric | direct_llm | traditional_rag | agentic_rag |
|---|---|---|---|
| Correctness (mean) | 0.32 | 0.79 | 0.85 |
|   - answerable | 0.11 | 1.00 | 0.89 |
|   - multi_document | 0.22 | 0.83 | 1.00 |
|   - follow_up | 0.25 | 0.62 | 0.75 |
|   - ambiguous | 0.67 | 0.00 | 0.67 |
|   - unanswerable | 0.75 | 1.00 | 0.75 |
| Citation validity | N/A | 1.00 | 1.00 |
| Claim support (lexical proxy) | N/A | 0.98 | 0.97 |
| Source precision | N/A | 0.92 | 0.97 |
| Retrieval recall | N/A | 0.87 | 1.00 |
| Failed runs | 0 | 0 | 2 |
| Latency s (mean) | 1.33 | 1.96 | 8.59 |
| LLM calls (mean) | 1.00 | 1.00 | 4.85 |
| Agent calls (mean) | 1.00 | 2.00 | 7.69 |
| Retrieval rounds (mean) | 0.00 | 1.00 | 1.08 |
| Prompt tokens (mean) | 96.65 | 1587.46 | 4797.31 |
| Completion tokens (mean) | 129.12 | 344.65 | 1359.27 |

## Failed cases (first 10 per system)

### direct_llm
- **q01** (answerable) How many credit hours must an undergraduate complete to graduate from NVU?  
  expected: An undergraduate must successfully complete 132 credit hours to graduate.  
  got (answered): "NVU" could refer to several institutions, such as Northern Vermont University or Northeastern Vermont... or others. Which one do you mean? Once I know, I can tell you the credit-hour requirement, though I may not have current details, so check the school's catalog.
- **q03** (answerable) How many books can an undergraduate student borrow from the library, and for how long?  
  expected: Undergraduate students may borrow up to 10 books for 21 days.  
  got (answered): I don't know which library or institution you mean, since borrowing limits and loan periods vary widely between universities and libraries. Could you tell me which library you're asking about? Most university library websites or the circulation desk will list the current limits and loan periods.
- **q04** (answerable) What is the minimum length of an NVU account password?  
  expected: Passwords must contain at least 12 characters (and must be changed every 180 days).  
  got (answered): I don't have reliable information about an "NVU account" password policy. NVU could refer to Northern Vermont University, the Nvu web editor, or another organization. Which one do you mean, and where do you need the password rule from (for example, a login page or policy document)?
- **q05** (answerable) How many free counseling sessions does a student get each semester?  
  expected: Students get 6 free individual counseling sessions per semester, each lasting 50 minutes.  
  got (answered): I don't have enough context to answer this accurately, since I don't know which school or institution you're asking about. Could you tell me the name of the college or university? Counseling session limits vary widely between schools, so once I know the institution, I can share what I know or sugges
- **q06** (answerable) What is the application deadline for student housing in the fall semester?  
  expected: The housing application deadline for the fall semester is 1 August.  
  got (answered): I don't have information about a specific institution's student housing deadlines, so I can't give you a date. Could you tell me which university or college you're asking about? Housing application deadlines are usually listed on the school's housing office website, and I can help you look for that 
- **q07** (answerable) How long must the required internship last?  
  expected: The internship lasts a minimum of 8 weeks of full-time work, which is at least 320 hours.  
  got (answered): I can't tell which internship you mean, since the question doesn't specify a program, school, profession, or location. Could you share more details, such as the program or country it's associated with? With that, I can look up or explain the required duration.
- **q08** (answerable) What SimCheck similarity score causes coursework to be referred to the instructor for review?  
  expected: A similarity score above 25% is referred to the instructor for review.  
  got (answered): I don't know the specific SimCheck similarity score that triggers referral to an instructor. Thresholds like this are usually set by the institution or course policy rather than the tool itself. Your course syllabus, academic integrity policy, or instructor would be the best place to confirm it.
- **q09** (answerable) How long does an expedited ethics review by the Research Ethics Committee take?  
  expected: An expedited review receives a decision within 10 working days.  
  got (answered): I don't have information about a specific Research Ethics Committee's expedited review timeline, since procedures vary by institution. Could you tell me which institution or committee you're asking about? Its website or submission guidelines will usually state the expected turnaround time.
- **q10** (multi_document) If a student holds the 50% Academic Excellence Scholarship and registers for 15 credit hours, how much tuition do they still have to pay?  
  expected: Undergraduate tuition is 3,500 EGP per credit hour, so 15 credit hours cost 52,500 EGP; the 50% scholarship halves the tuition, leaving 26,250 EGP (the scholarship does not cover the student services fee or lab fees).  
  got (answered): I don't have the specific tuition rate or scholarship terms for your institution, so I can't calculate the exact amount. The general formula is: (credit hours × per-credit tuition rate) × 50%, plus any mandatory fees that the scholarship may not cover. If you tell me your school's per-credit tuition
- **q11** (multi_document) I was sick and saw a private doctor. What do I need to do for my absences to be excused, and by when?  
  expected: The outside doctor's report must be validated by the NVU Health Center within 2 working days of the visit, and the stamped certificate must be submitted to the Office of Student Affairs within 5 working days of returning to class.  
  got (answered): This depends on your school or employer's attendance policy, so I need a few details: Which school, university, or workplace is this for, and in what country or region? Many places require a doctor's note on official letterhead, sometimes with dates of illness, and a deadline such as within 3 to 5 s

### traditional_rag
- **q10** (multi_document) If a student holds the 50% Academic Excellence Scholarship and registers for 15 credit hours, how much tuition do they still have to pay?  
  expected: Undergraduate tuition is 3,500 EGP per credit hour, so 15 credit hours cost 52,500 EGP; the 50% scholarship halves the tuition, leaving 26,250 EGP (the scholarship does not cover the student services fee or lab fees).  
  got (answered): A student taking 15 credit hours pays 52,500 EGP in tuition before any award [1]. With the 50% award, 52,500 × 50% = 26,250 EGP is covered, leaving 52,500 − 26,250 = 26,250 EGP to pay [2][1].
- **q13** (multi_document) What is the maximum credit load for a full-time master's student per semester, and how much tuition do they pay per credit hour?  
  expected: A full-time graduate student registers for 9 to 12 credit hours per semester, and graduate tuition is 5,000 EGP per credit hour.  
  got (answered): A full-time graduate student registers for 9 to 12 credit hours per semester, so the maximum is 12 credit hours [1]. The passages do not state the tuition amount per credit hour; they say only that tuition amounts are listed in a separate Tuition and Fees document [2].
- **q18** (follow_up) How many times can I renew it?  
  expected: Each loan can be renewed twice through NVU Connect, unless another reader has reserved the book.  
  got (insufficient_evidence): The documents do not contain this information.
- **q19** (follow_up) How much is the deposit for that, and do I get it back?  
  expected: The housing deposit is 2,000 EGP. It is refundable and is returned within 30 days after check-out, minus the cost of any damage.  
  got (answered): The acceptance deposit is 3,000 EGP, which is deducted from your first-semester tuition [1]. It is not returned if you are admitted and do not enroll [1], and if you cancel before the first day of classes, you receive all other payments back except that deposit [2].
- **q20** (ambiguous) What is the deadline?  
  expected: Which deadline do you mean, for example admission applications, course registration, housing applications, graduation applications or study abroad?  
  got (answered): The application deadline for the fall semester is 15 July [1]. The deadline for the spring semester is 15 December [1].
- **q21** (ambiguous) How many credits do I need?  
  expected: Do you mean the credits needed to graduate, the credit load allowed per semester, or the credits for a master's degree?  
  got (answered): At least 66 credit hours must be earned at NVU, regardless of credits transferred from other institutions [1]. The 6 credit hour capstone project is one required component [1].
- **q22** (ambiguous) How long do I have to appeal?  
  expected: What are you appealing: a grade, an academic dismissal, an academic integrity decision, or a disciplinary decision?  
  got (answered): The deadline depends on the type of decision: 7 working days for an academic integrity decision [1], 7 working days for a student condu

### agentic_rag
- **q03** (answerable) How many books can an undergraduate student borrow from the library, and for how long?  
  expected: Undergraduate students may borrow up to 10 books for 21 days.  
  got (failed): The request could not be completed: Revision limit of 2 reached.
- **q18** (follow_up) How many times can I renew it?  
  expected: Each loan can be renewed twice through NVU Connect, unless another reader has reserved the book.  
  got (failed): The request could not be completed: Revision limit of 2 reached.
- **q22** (ambiguous) How long do I have to appeal?  
  expected: What are you appealing: a grade, an academic dismissal, an academic integrity decision, or a disciplinary decision?  
  got (insufficient_evidence): The available documents do not contain enough information to answer this question reliably. Missing: The passages give appeal deadlines for several different situations: a grade appeal to the Department Chair within 10 working days after grades are published, an appeal of an Ombudsperson decision wi
- **q25** (unanswerable) How can I try out for the university football team?  
  expected: The documents do not contain this information.  
  got (answered): [General knowledge - not from the uploaded documents] Start by checking your school's athletics website for open tryout dates or walk-on information, and contact the football coaching staff directly by email. Most programs also require a physical exam, proof of enrollment, and eligibility paperwork,
