# Fundamentals of Quantum Computing and Quantum Information

## 1. Introduction to Quantum Information Science
Quantum computing leverages the fundamental principles of quantum mechanics—namely superposition, interference, and entanglement—to process information in ways that classical computers cannot replicate efficiently.

### Classical Bits vs. Qubits
A classical bit can exist in one of two distinct states: 0 or 1.
In contrast, a quantum bit (qubit) can exist in a linear superposition of the basis states $|0\rangle$ and $|1\rangle$:
$$|\psi\rangle = \alpha |0\rangle + \beta |1\rangle$$
where $\alpha$ and $\beta$ are complex probability amplitudes satisfying the normalization condition $|\alpha|^2 + |\beta|^2 = 1$.

## 2. Fundamental Quantum Phenomena

### Superposition
Superposition allows a quantum system of $n$ qubits to simultaneously represent a linear combination of all $2^n$ computational basis states. This exponential state space is the foundation of quantum parallelism.

### Entanglement
Entanglement is a purely quantum correlation where the quantum state of two or more particles cannot be described independently of the state of the other particles, regardless of spatial distance. The canonical two-qubit maximally entangled states are called Bell states.

### Quantum Interference
Quantum algorithms are designed so that constructive interference amplifies the probability amplitudes of correct solutions, while destructive interference cancels out incorrect answers before measurement occurs.

## 3. Notable Quantum Algorithms
- **Shor's Algorithm (1994)**: Solves integer factorization and discrete logarithms in polynomial time $O((\log N)^3)$, rendering classical RSA and ECC cryptography vulnerable to quantum attacks.
- **Grover's Algorithm (1996)**: Performs unstructured database search in $O(\sqrt{N})$ time, providing a quadratic speedup over classical $O(N)$ brute-force search.
- **VQE (Variational Quantum Eigensolver)**: A hybrid quantum-classical algorithm used on NISQ (Noisy Intermediate-Scale Quantum) hardware to calculate molecular ground state energies for chemical synthesis and material discovery.

## 4. Hardware Technologies
Major physical implementations of qubits include:
1. **Superconducting Transmon Qubits** (IBM, Google Quantum AI)
2. **Trapped Ion Systems** (IonQ, Quantinuum)
3. **Photonic Quantum Computers** (PsiQuantum, Xanadu)
4. **Neutral Atom Arrays** (QuEra, Pasqal)
