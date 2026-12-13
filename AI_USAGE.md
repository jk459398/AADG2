# AI usage

AI assistant used: Claude (Anthropic), through Claude Code and Gemini Neon through Google Antigravity.

## Scope

The AI was used as a helper, it helped with:

- **Pipeline design**
- **Project scaffold**
- **Implementing pipeline steps**
- **Testing and benchmarking**
- **README**
- **Improving and reviewing the code**

## Prompts

1. Read the assingmnet and the lecture slides and explain the goal of the assignment.
2. Write me a TODO list that I can post on GitHub for my team outlining what needs to be done.
3. Let's go through everything step by step, starting from the beginning. What should the files look like for this task? Write them in Python.
5. How can I test these files locally if I can't send them via SSH and can't open them on Linux?
6. Give me a command that will download all the files from the server to my local machine at once so I can run the calculations on all of them locally.
7. Are those scores correct? (pasted output of test_kmers.py and bench.py from PowerShell)
8. Are those scores correct? (pasted results: run_eval.py rounds 2 and 3, classifier.py on the full data scored with evaluate.py, analyze.py)
9. Are those scores correct? (pasted output of running classifier.py on the students server: time, memory)
10. Are those scores correct? (pasted output of evaluate.py for the server result)
11. Are those scores correct?  (pasted results of downsample.py: CSV file and plot)
12. Analyze the existing codebase and rewrite `README.md` in English.
13. Replace custom NumPy hashing with the standard `mmh3` library.
14. Provide commands to test locally and run the full `train1`/`test1` benchmark on the `students` server from the repo root.
15. How to simplify `canonical_kmer_hashes`?
16. Implement this simplified version.
17. Explain how `_LUT`, `iter_code_chunks`, and the rest of `classifier.py` work.
18. Review `classifier.py` for unnecessary slop
19. Commit and push the refactored changes.
20. add multithreading/multiprocessing to downsample. Don't overcomplicate just run the different runs in parrallel
21. Make a slide deck about our approach to this assignment. Do not put any slop on the slides. Keep them simple and informative. 