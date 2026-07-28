import numpy as np
from pyqpanda import *
from math import pi, sqrt
from pyqpanda import Toffoli as CCNOT
def build_oracle(qvec, aux, anc1, anc2):
    """
    构建 Oracle，翻转 |1010> 的相位
    qvec: [q0,q1,q2,q3] 对应 |q3 q2 q1 q0>，目标 |1010> 即 q3=1,q2=0,q1=1,q0=0
    """
    circuit = QCircuit()
    # 将目标态中的 0 翻转为 1，使全态变为 |1111>
    circuit << X(qvec[2])   # q2 原为 0 -> 1
    circuit << X(qvec[0])   # q0 原为 0 -> 1

    # 用两个辅助比特实现四控 X
    circuit << CCNOT(qvec[3], qvec[2], anc1)
    circuit << CCNOT(qvec[1], qvec[0], anc2)
    circuit << CCNOT(anc1, anc2, aux)

    # 相位翻转
    circuit << Z(aux)

    # 逆操作，恢复辅助比特
    circuit << CCNOT(anc1, anc2, aux)
    circuit << CCNOT(qvec[1], qvec[0], anc2)
    circuit << CCNOT(qvec[3], qvec[2], anc1)

    # 恢复 X
    circuit << X(qvec[2])
    circuit << X(qvec[0])

    return circuit
def build_diffusion_with_ancillas(qvec, aux, anc1, anc2):
    """
    标准扩散算子 D = H⊗n · X⊗n · (多控 Z) · X⊗n · H⊗n
    """
    circuit = QCircuit()
    # H 所有
    for q in qvec:
        circuit << H(q)
    # X 所有
    for q in qvec:
        circuit << X(q)

    # 四控 Z（等价于四控 X + Z）
    circuit << CCNOT(qvec[3], qvec[2], anc1)
    circuit << CCNOT(qvec[1], qvec[0], anc2)
    circuit << CCNOT(anc1, anc2, aux)
    circuit << Z(aux)
    circuit << CCNOT(anc1, anc2, aux)
    circuit << CCNOT(qvec[1], qvec[0], anc2)
    circuit << CCNOT(qvec[3], qvec[2], anc1)

    # 恢复 X 和 H
    for q in qvec:
        circuit << X(q)
    for q in qvec:
        circuit << H(q)

    return circuit

def main():
    # 初始化虚拟机
    init()
    qvm = CPUQVM()
    qvm.init_qvm()

    # 申请量子比特：4个控制 + 3个辅助
    q = qvm.qAlloc_many(4)
    aux = qvm.qAlloc()
    anc1 = qvm.qAlloc()
    anc2 = qvm.qAlloc()
    cbits = qvm.cAlloc_many(4)

    # ---------- 1. 制备均匀叠加态 ----------
    prog = QProg()
    for qubit in q:
        prog << H(qubit)

    # 可视化：打印初始叠加态电路（仅 H 门部分）
    print("===== 初始叠加态电路 =====")
    # 方法1：直接打印 QProg（如果支持）
    try:
        print(prog)
    except:
        # 方法2：输出指令列表
        print("H gates on all 4 qubits")

    # 验证初始叠加态：测量所有控制比特
    measure_prog = QProg()
    measure_prog << prog
    measure_prog << measure_all(q, cbits)
    shots_init = 1000
    result_init = qvm.run_with_configuration(measure_prog, cbits, shots_init)
    print("\n===== 初始均匀叠加态测量结果（1000次）=====")
    for state, count in result_init.items():
        state_padded = state.zfill(4)
        prob = count / shots_init
        print(f"|{state_padded}> : {count:3d} 次, 概率 {prob:.4f}")
    # 检查是否接近 1/16 ≈ 0.0625
    avg_prob = 1/16
    print(f"\n理论均匀概率: {avg_prob:.4f}")

    # ---------- 2. 构建完整 Grover 程序 ----------
    # 重新构建 prog（从叠加态开始）
    prog = QProg()
    for qubit in q:
        prog << H(qubit)

    # 最佳迭代次数
    N = 16
    k = int(np.floor(pi/4 * sqrt(N)))
    print(f"\n最佳迭代次数: {k}")

    # 添加 Grover 迭代
    for _ in range(k):
        prog << build_oracle(q, aux, anc1, anc2)
        prog << build_diffusion_with_ancillas(q, aux, anc1, anc2)

    # 测量
    prog << measure_all(q, cbits)

    # ---------- 3. 可视化完整电路 ----------
    print("\n===== 完整 Grover 电路（文本表示）=====")
    try:
        # PyQPanda3 可能提供 to_originir 或直接 print
        circuit_str = str(prog)
        # 限制输出长度，避免过长
        if len(circuit_str) > 2000:
            print(circuit_str[:2000] + "\n... (输出过长，已截断)")
        else:
            print(circuit_str)
    except:
        print("无法直接打印电路，请使用 pyqpanda 提供的其他可视化方法。")

    # ---------- 4. 运行并输出结果 ----------
    shots = 1000
    result = qvm.run_with_configuration(prog, cbits, shots)

    print("\n===== Grover 算法测量结果（1000次）=====")
    for state, count in result.items():
        state_padded = state.zfill(4)
        int_state = int(state_padded, 2)
        prob = count / shots
        if prob > 0.01:  # 只显示概率 >1% 的态，减少输出
            print(f"|{state_padded}> (十进制 {int_state:2d}) : {count:3d} 次, 概率 {prob:.4f}")
        else:
            print(f"|{state_padded}> : {count:3d} 次, 概率 {prob:.4f}")

    target = '1010'
    target_count = result.get(target, 0)
    print(f"\n🎯 目标态 |{target}> 出现次数: {target_count}, 概率: {target_count/shots:.4f}")

    qvm.finalize()
    finalize()

if __name__ == "__main__":
    main()