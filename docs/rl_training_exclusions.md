# Kernels left out of RL training

Four of the 151 TSVC kernels are temporarily excluded from RL training. 147 remain.
The evaluation set, all 136 SimdBench tasks, is unchanged.

The list is in `src/verification/exclusions.py`, and `main.py` applies it when it loads the data.

## The rule

A kernel is excluded only if both hold:

1. every result is computed from the result just before it;
2. that chain multiplies, squares or divides the earlier result, so it cannot be split into independent parts.

AVX works on eight values at once, so it needs eight values that do not wait for each other.
In these kernels AVX can only decorate scalar work. Requiring it would reward the wrong thing.

| Kernel | Main step | Why |
| --- | --- | --- |
| s232 | `a[i] = a[i-1] * a[i-1] + b[i]` | squares the previous result |
| s321 | `a[i] += a[i-1] * b[i]` | multiplies the previous result |
| s322 | `a[i] += a[i-1] * b[i] + a[i-2] * c[i]` | multiplies the two previous results |
| s2111 | `a[j][i] = (a[j][i-1] + a[j-1][i]) / 1.9` | needs the left and the upper result |

For s2111 we wrote a solution that uses AVX for the upper values only. It passed the AVX check
at 4.0% but ran at 0.88 times the scalar speed, which shows the problem.

Rewrites do exist, such as working along diagonals in s2111. They are much more complex and
not what we want a 1.5B model to learn first.

## Kernels that look serial but stay in

Running sums also use the previous result. But additions can be regrouped, so AVX works well.
Measured once each on a shared cloud machine, with solutions in `src/tests/known_good/`:

| Kernel | AVX speed compared with scalar |
| --- | --- |
| s242 | 12.2x |
| s221 | 4.5x |
| s323 | 3.6x |
| s3112 | 2.1x |

These also stay in, although our correct AVX version was slower than the scalar code:
s1221 (0.67x) and s341 (0.56x). Correct AVX is possible there, and speed is not part of the reward.

## When to revisit

- After the first RL run, list the kernels that never earned a reward.
- For 100 of the 151 kernels we know AVX can be used: GCC vectorizes the scalar code by itself, or we have a
  hand-written solution. Four of the other 51 are excluded. The remaining 47 have no example yet, so more may
  turn out unsuitable.
