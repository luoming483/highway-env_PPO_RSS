from pathlib import Path
from docx import Document
import revise_chapter2_literature10 as base
ROOT=Path(__file__).resolve().parents[2]
OUTDIR=ROOT/"runs/thesis_chapter2_literature10_final"
OUT=OUTDIR/"chapter.docx"
SHORT={
"（1）":"（1）Chu等综述了问卷、轨迹特征、监督学习和无监督学习等辨识路线，指出短时观测应优先使用车辆运动特征。本文据此选用期望车头时距作为可解释的短时特征。［7］",
"（2）":"（2）吕能超等利用约3 s车头时距区分驾驶风格，说明短窗口也能形成稳定差异。该研究输出离散类别，未继续处理风格概率对轨迹预测的影响。［10］",
"（3）":"（3）Xue等用车速、相对速度、距离和加速度特征识别风险风格，DWT结合SVM取得较好结果。其标签侧重碰撞风险，本文则单独描述跟车间隔偏好。［11］",
"（4）":"（4）Bhattacharyya等用粒子滤波在线估计IDM参数，使规则模型能够适应个体驾驶行为。本文同样保持模型可解释性，但输出期望时距的后验概率，便于接入换道决策。［12］",
"（5）":"（5）Higgs和Abbas先分割跟驰片段再聚类，发现同一驾驶员在一个跟驰过程中也会改变行为。该方法揭示了时变性，但不直接给出短时轨迹预测。［21］",
"（6）":"（6）Wang等用NGSIM数据区分保守型和激进型，并分别建立跟驰控制模型，比较了安全、舒适和效率差异。本文进一步保留三类内部的时距差异。［22］",
"（7）":"（7）Hénein将时变IDM与神经过程结合，能够生成已观测和未观测风格的跟驰轨迹。本文不引入复杂生成网络，而用六个时距点表示风格不确定性。［23］",
"（8）":"（8）Gindele等用动态贝叶斯网络联合估计交通行为和未来轨迹，并考虑车辆交互与观测噪声。本文把贝叶斯更新限定在目标车道后车的切入前跟驰记录。［24］",
"（9）":"（9）Galceran等用贝叶斯变点检测识别邻车正在执行的离散策略，并把结果用于自车规划。本文只对目标车道后车局部辨识，并用85%概率覆盖控制进入博弈的响应数量。［25］",
"（10）":"（10）Liu等把驾驶员特征、意图估计和高斯过程结合，输出带不确定性的轨迹预测。本文关注高速公路短时切入后的纵向响应，并在每个候选切入方案下重新计算后车运动。［26］",
}
def main():
    base.main()
    d=Document(base.OUT)
    for p in d.paragraphs:
        if p.text.startswith('2.2.3'):
            p.clear(); p.add_run('2.2.3　驾驶风格辨识相关研究综述')
        for prefix,text in SHORT.items():
            if p.text.startswith(prefix):
                p.clear(); p.add_run(text)
                break
        if p.text.startswith('[19]'):
            p.clear(); p.add_run('[19] Geiger P., Straehle C.-N. Learning Game-Theoretic Models of Multiagent Trajectories Using Implicit Layers. 2021, AAAI, 35, 4950–4958.')
        if p.text.startswith('[20]'):
            p.clear(); p.add_run('[20] Bosch Research. Highway Eagle Eye (HEE) data set. GitHub archive, CC BY-SA 4.0.')
        if p.text.strip()=='本章参考文献':
            p.paragraph_format.page_break_before=False
    OUTDIR.mkdir(parents=True,exist_ok=True)
    d.save(OUT)
    print(OUT)
if __name__=='__main__': main()
