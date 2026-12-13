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
3. (pasted output of test_kmers.py and bench.py from PowerShell)
4. (pasted results: run_eval.py rounds 2 and 3, classifier.py on the full data scored with evaluate.py, analyze.py)
5. (pasted output of running classifier.py on the students server: time, memory)
6. (pasted output of evaluate.py for the server result)
7. (pasted results of downsample.py: CSV file and plot)
8. Analyze the existing codebase and rewrite `README.md` in English.
9. Replace custom NumPy hashing with the standard `mmh3` library.
10. Provide commands to test locally and run the full `train1`/`test1` benchmark on the `students` server from the repo root.
11. Suggest ways to simplify `canonical_kmer_hashes` so it is easier to read and explain.
12. Implement this simplified version.
13. Explain how `_LUT`, `iter_code_chunks`, and the rest of `classifier.py` work.
14. Review `classifier.py` for unnecessary boilerplate
15. Commit and push the refactored changes.
16. Conceptual question: why use `mmh3` instead of a random permutation of $[0, 4^k)$?
