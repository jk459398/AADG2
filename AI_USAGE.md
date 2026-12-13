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
2. Analyze the existing codebase and rewrite `README.md` in English.
3. Replace custom NumPy hashing with the standard `mmh3` library.
4. Provide commands to test locally and run the full `train1`/`test1` benchmark on the `students` server from the repo root.
5. Suggest ways to simplify `canonical_kmer_hashes` so it is easier to read and explain.
6. Implement this simplified version.
7. Explain how `_LUT`, `iter_code_chunks`, and the rest of `classifier.py` work.
8. Review `classifier.py` for unnecessary boilerplate
9. Commit and push the refactored changes.
10. Conceptual question: why use `mmh3` instead of a random permutation of $[0, 4^k)$?
