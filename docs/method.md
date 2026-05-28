# Method Notes

Stage 1 implements the frozen-backbone baseline surface. The future SafeSteer
loop will keep the same policy output contract and insert critic scoring,
risk filtering, reranking, and recovery between candidate generation and
environment stepping.

