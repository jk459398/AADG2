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

1. here's the assignment pdf and the sample data. what is this project actually about? make me a todo of what we need to do
2. can you rewrite that so i can paste it into our github for the team? with who does what
3. ok let's start from the beginning. set up the project files and a readme
4. how do i read the fasta.gz files without loading everything into memory
5. write the k-mer part. it has to be numpy, we can't use any k-mer libraries
6. what's fracminhash and should we use it instead of minhash?
7. how do i know the k-mers are actually right? write some test for it
8. is it fast enough? we need under 2 min per 1M reads
9. is this ok?
10. ok now how do we compare a test sample to the cities
11. auc is like 0.7, how do we get it higher
12. why does normalizing the rows help so much?
13. how do we pick k without cheating on the test set
14. which settings should we go with
15. let's do the downsampling extra items, the train one and the test one
16. clean up classifier.py, it's messy
17. update the readme so it matches the code
