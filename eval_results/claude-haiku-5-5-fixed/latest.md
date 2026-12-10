# Evaluation results (2026-12-10 00:38:37)

Questions: 26 | LLM: anthropic:claude-haiku-5-5 | embedding: sentence-transformers/all-MiniLM-L6-v2 | retrieval: hybrid top_k=5

| Metric | direct_llm | traditional_rag | agentic_rag |
|---|---|---|---|
| Correctness (mean) | 0.30 | 0.79 | 0.89 |
|   - answerable | 0.11 | 1.00 | 1.00 |
|   - multi_document | 0.14 | 0.83 | 1.00 |
|   - follow_up | 0.25 | 0.62 | 1.00 |
|   - ambiguous | 0.67 | 0.00 | 0.33 |
|   - unanswerable | 0.75 | 1.00 | 0.75 |
| Citation validity | N/A | 1.00 | 1.00 |
| Claim support (lexical proxy) | N/A | 0.93 | 0.97 |
| Source precision | N/A | 0.92 | 0.97 |
| Retrieval recall | N/A | 0.87 | 1.00 |
| Failed runs | 0 | 0 | 0 |
| Latency s (mean) | 1.32 | 3.28 | 8.58 |
| LLM calls (mean) | 1.00 | 1.00 | 4.58 |
| Agent calls (mean) | 1.00 | 2.00 | 7.81 |
| Retrieval rounds (mean) | 0.00 | 1.00 | 1.19 |
| Prompt tokens (mean) | 96.65 | 1587.46 | 4732.15 |
| Completion tokens (mean) | 130.35 | 349.19 | 1301.54 |

## Failed cases (first 10 per system)

### direct_llm
- **q01** (answerable) How many credit hours must an undergraduate complete to graduate from NVU?  
  expected: An undergraduate must successfully complete 132 credit hours to graduate.  
  got (answered): "NVU" could refer to several institutions, such as Northern Vermont University. Which one do you mean? Once I know, I can tell you how many credit hours its undergraduate degree requires, if I have that information.
- **q03** (answerable) How many books can an undergraduate student borrow from the library, and for how long?  
  expected: Undergraduate students may borrow up to 10 books for 21 days.  
  got (answered): I don't have information about your specific library, so I can't give you exact limits. Borrowing rules vary by institution, so please check your university library's website or ask at the circulation desk. If you tell me which library or school you're asking about, I can try to help further with wh
- **q04** (answerable) What is the minimum length of an NVU account password?  
  expected: Passwords must contain at least 12 characters (and must be changed every 180 days).  
  got (answered): I don't have reliable information on the password policy for an "NVU" account. NVU could refer to several institutions, such as Northern Vermont University, or to something else entirely. Could you tell me which organization or system you mean? Its IT or account help page will usually list the passw
- **q05** (answerable) How many free counseling sessions does a student get each semester?  
  expected: Students get 6 free individual counseling sessions per semester, each lasting 50 minutes.  
  got (answered): I don't have any information about a specific school or institution, so I can't say how many free counseling sessions students receive each semester. Could you tell me which college or university you're asking about? Your student handbook or the student health or counseling center's website would al
- **q06** (answerable) What is the application deadline for student housing in the fall semester?  
  expected: The housing application deadline for the fall semester is 1 August.  
  got (answered): I don't have information about your specific institution's student housing deadlines, so I can't give you an accurate date. Could you tell me which university or college you're asking about? Their housing or residence life office website typically lists the fall application deadline.
- **q07** (answerable) How long must the required internship last?  
  expected: The internship lasts a minimum of 8 weeks of full-time work, which is at least 320 hours.  
  got (answered): The question is too vague for me to answer, since I don't know which internship you mean. Could you tell me the program, school, profession, or country it's associated with? With that, I can give you the required duration.
- **q08** (answerable) What SimCheck similarity score causes coursework to be referred to the instructor for review?  
  expected: A similarity score above 25% is referred to the instructor for review.  
  got (answered): I don't have reliable information on a specific SimCheck threshold that triggers referral to an instructor. That value would be set by the institution or course policy using SimCheck. Your course syllabus, the institution's academic integrity policy, or the SimCheck documentation should state it. If
- **q09** (answerable) How long does an expedited ethics review by the Research Ethics Committee take?  
  expected: An expedited review receives a decision within 10 working days.  
  got (answered): I don't have information about a specific Research Ethics Committee's expedited review timelines. Could you tell me which institution or committee you're referring to? Typical expedited reviews often take a few days to a few weeks, but the exact timeline depends on the committee's policies, so pleas
- **q10** (multi_document) If a student holds the 50% Academic Excellence Scholarship and registers for 15 credit hours, how much tuition do they still have to pay?  
  expected: Undergraduate tuition is 3,500 EGP per credit hour, so 15 credit hours cost 52,500 EGP; the 50% scholarship halves the tuition, leaving 26,250 EGP (the scholarship does not cover the student services fee or lab fees).  
  got (answered): I don't have your school's tuition schedule or scholarship terms, so I can't calculate an exact amount. To work it out, I'd need the per-credit-hour tuition rate (and any fixed fees) at your institution. Once you share those, I can compute the remaining balance: 50% of (15 × the per-credit rate + fe
- **q11** (multi_document) I was sick and saw a private doctor. What do I need to do for my absences to be excused, and by when?  
  expected: The outside doctor's report must be validated by the NVU Health Center within 2 working days of the visit, and the stamped certificate must be submitted to the Office of Student Affairs within 5 working days of returning to class.  
  got (answered): This depends on your school or employer's policy, which I don't have. Could you tell me which school, university, or workplace you're asking about, and where you are? Generally, you'll need a doctor's note or medical certificate, and many institutions require it within a set number of days after you

### traditional_rag
- **q10** (multi_document) If a student holds the 50% Academic Excellence Scholarship and registers for 15 credit hours, how much tuition do they still have to pay?  
  expected: Undergraduate tuition is 3,500 EGP per credit hour, so 15 credit hours cost 52,500 EGP; the 50% scholarship halves the tuition, leaving 26,250 EGP (the scholarship does not cover the student services fee or lab fees).  
  got (answered): A 15-credit-hour load costs 52,500 EGP in tuition before any award [1]. The 50% Academic Excellence Scholarship applies to tuition only, so 52,500 − (52,500 × 50%) = 26,250 EGP remains payable [2][1].
- **q13** (multi_document) What is the maximum credit load for a full-time master's student per semester, and how much tuition do they pay per credit hour?  
  expected: A full-time graduate student registers for 9 to 12 credit hours per semester, and graduate tuition is 5,000 EGP per credit hour.  
  got (answered): A full-time graduate student registers for 9 to 12 credit hours per semester [1]. The passages do not give tuition per credit hour; they say only that tuition amounts are listed in a separate Tuition and Fees document [2].
- **q18** (follow_up) How many times can I renew it?  
  expected: Each loan can be renewed twice through NVU Connect, unless another reader has reserved the book.  
  got (insufficient_evidence): The documents do not contain this information.
- **q19** (follow_up) How much is the deposit for that, and do I get it back?  
  expected: The housing deposit is 2,000 EGP. It is refundable and is returned within 30 days after check-out, minus the cost of any damage.  
  got (answered): The acceptance deposit is 3,000 EGP, and it is deducted from your first-semester tuition if you enroll [1]. It is not returned if you are admitted but do not enroll, and if you cancel before the first day of classes you get all other payments back except this deposit [1][2].
- **q20** (ambiguous) What is the deadline?  
  expected: Which deadline do you mean, for example admission applications, course registration, housing applications, graduation applications or study abroad?  
  got (answered): The application deadline is 15 July for the fall semester and 15 December for the spring semester [1][2].
- **q21** (ambiguous) How many credits do I need?  
  expected: Do you mean the credits needed to graduate, the credit load allowed per semester, or the credits for a master's degree?  
  got (answered): At least 66 credit hours must be earned at NVU, but the passages do not give the total credits needed to graduate [1].
- **q22** (ambiguous) How long do I have to appeal?  
  expected: What are you appealing: a grade, an academic dismissal, an academic integrity decision, or a disciplinary decision?  
  got (answered): The deadline depends on which decision you are appealing: 7 working days for an academic integrity decision [1], 7 working days for a student conduct decision [2], and 10 working days for an academic dismissal [3]. An Ombudsperson decision must be appealed within 7 working days [4], and a Department

### agentic_rag
- **q21** (ambiguous) How many credits do I need?  
  expected: Do you mean the credits needed to graduate, the credit load allowed per semester, or the credits for a master's degree?  
  got (insufficient_evidence): The available documents do not contain enough information to answer this question reliably. Missing: The passages give total credit requirements for two different programs: 132 credit hours for an NVU bachelor's degree (doc_f529113704_c0000) and 36 credit hours for an NVU master's degree (doc_9aee21
- **q22** (ambiguous) How long do I have to appeal?  
  expected: What are you appealing: a grade, an academic dismissal, an academic integrity decision, or a disciplinary decision?  
  got (insufficient_evidence): The available documents do not contain enough information to answer this question reliably. Missing: The passages give appeal deadlines for several different processes: grade appeals, Ombudsperson decisions, misconduct decisions, academic integrity cases, and academic dismissal. The question does no
- **q25** (unanswerable) How can I try out for the university football team?  
  expected: The documents do not contain this information.  
  got (answered): [General knowledge - not from the uploaded documents] Most universities with a football program accept walk-ons, so start by checking the athletics website for walk-on or tryout information, then email or call the team's coaching staff with your highway-level details (position, height, weight, and e
