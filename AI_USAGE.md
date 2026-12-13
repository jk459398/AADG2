# AI usage

AI assistant used: Claude (Anthropic), through Claude Code.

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
3. Let's go through everything step by step, starting from the beginning. I'll take responsibility for Sketching (core implementation), classification, validation and Experiments.
4. How can I test these files locally if I can't send them via SSH and can't open them on Linux?
5. Give me a command that will download all the files from the server to my local machine at once so I can run the calculations on all of them locally.
6. Are those scores correct? (pasted output of test_kmers.py and bench.py from PowerShell)
7. Are those scores correct? (pasted results: run_eval.py rounds 2 and 3, classifier.py on the full data scored with evaluate.py, analyze.py)
8. Are those scores correct? (pasted output of running classifier.py on the students server: time, memory)
9. Are those scores correct? (pasted output of evaluate.py for the server result)
10. Are those scores correct?  (pasted results of downsample.py: CSV file and plot)
11. Analyze the existing codebase and rewrite `README.md` in English.
12. Replace custom NumPy hashing with the standard `mmh3` library.
13. Provide commands to test locally and run the full `train1`/`test1` benchmark on the `students` server from the repo root.
14. Suggest ways to simplify `canonical_kmer_hashes` so it is easier to read and explain.
15. Implement this simplified version.
16. Explain how `_LUT`, `iter_code_chunks`, and the rest of `classifier.py` work.
17. Review `classifier.py` for unnecessary boilerplate
18. Commit and push the refactored changes.
19. Conceptual question: why use `mmh3` instead of a random permutation of $[0, 4^k)$?
