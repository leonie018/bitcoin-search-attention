"""预测下月比特币搜索热度。运行 python attention.py --help 查看参数。"""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PANEL = Path("gpr/10_GPR控制变量补全面板.csv")
PRICE = Path("daily/btc_usd_daily.csv")
A = ["high", "gap", "momentum", "ret", "rv"]
B = A + ["risk", "risk_change"]


def read_data(raw):
    """按列加载，避免误用旧项目中预先计算的变量。"""
    panel = pd.read_csv(raw / PANEL, usecols=["iso3", "year_month", "gt_btc", "gpr_all"])
    daily = pd.read_csv(raw / PRICE, usecols=["date", "close"], parse_dates=["date"])
    return panel, daily


def demo_data(seed=42):
    """构造虚拟地区及价格序列，仅供复现流程。"""
    rng = np.random.default_rng(seed)
    months = pd.period_range("2015-01", "2025-12", freq="M")
    rows = []
    for i in range(9):
        interest = 30
        for month in months:
            interest = np.clip(0.7 * interest + 10 + rng.normal(0, 9), 0, 100)
            risk = rng.gamma(2, 3) if i < 8 else np.nan
            rows.append((f"D{i:02d}", str(month), round(interest), risk))
    panel = pd.DataFrame(rows, columns=["iso3", "year_month", "gt_btc", "gpr_all"])
    days = pd.date_range("2015-11-30", "2025-12-31")
    price = 100 * np.exp(rng.normal(0, .02, len(days)).cumsum())
    return panel, pd.DataFrame({"date": days, "close": price})


def clean_panel(panel):
    p = panel.copy()
    p["month"] = pd.PeriodIndex(p.pop("year_month"), freq="M")
    if p[["iso3", "month"]].isna().any().any() or p.duplicated(["iso3", "month"]).any():
        raise ValueError("地区和月份必须完整且组合唯一")
    # 整段缺失的地区对 A、B 同时排除。局部缺失应查源，不能当作 0。
    empty = p.groupby("iso3").gpr_all.count().eq(0)
    p = p.loc[~p.iso3.isin(empty[empty].index)]
    retained = len(p)
    p = p[p.month.between("2015-01", "2025-12")].copy()
    p = p.sort_values(["iso3", "month"]).reset_index(drop=True)
    if p.empty or not p.groupby("iso3").size().eq(132).all():
        raise ValueError("每个地区须有连续的 132 个月，避免行移位跨过缺月")
    if not (p.gt_btc.between(0, 100).all() and p.gpr_all.ge(0).all()
            and np.isfinite(p.gpr_all).all()):
        raise ValueError("搜索或 GPR 数值缺失、非有限或超出范围")
    audit = {"原始地区月表": len(panel), "剔除 GPR 全缺失地区后": retained,
             "保留 2015—2025 年": len(p)}
    return p, audit


def monthly_market(daily):
    # 11 月 30 日是第一笔 12 月日收益的基期。先对齐日历再做差。
    price = daily.set_index("date")["close"]
    if not price.index.is_unique or price.index.hasnans:
        raise ValueError("价格日期为空或重复")
    price = price.reindex(pd.date_range("2015-11-30", "2025-12-31"))
    if not price.gt(0).all() or not np.isfinite(price).all():
        raise ValueError("所需日线缺失或价格无效")
    r = np.log(price).diff().iloc[1:]
    monthly = pd.DataFrame({"ret": r, "sq": r**2}).groupby(r.index.to_period("M")).sum()
    monthly["rv"] = np.sqrt(monthly.pop("sq"))
    return monthly


def build_features(panel, market):
    p = panel.copy()
    g = p.groupby("iso3", sort=False)
    p["q75"] = g.gt_btc.transform(lambda x: x.rolling(12).quantile(.75))
    p["high"] = p.gt_btc > p.q75
    p["gap"] = (p.gt_btc - p.q75) / (1 + p.q75)
    p["momentum"] = g.gt_btc.transform(lambda x: np.log1p(x).diff())
    p["risk"] = g.gpr_all.transform(lambda x: np.log1p(x).shift(1))
    p["risk_change"] = p.groupby("iso3").risk.diff()

    # 下月真实值只用于标签，建模时显式选取 A、B 清单。
    p["next_gt"] = g.gt_btc.shift(-1)
    p["target"] = p.month + 1
    d = p[p.target.between("2016-01", "2025-12")].copy()
    d = d.merge(market, left_on="month", right_index=True, how="left", validate="m:1")
    if d[B + ["q75", "next_gt"]].isna().any().any():
        raise ValueError("合并后的特征或标签缺失")
    d["y"] = (d.next_gt > d.q75).astype(int)
    return d.reset_index(drop=True)


def split_time(d):
    return (d[d.target <= "2021-12"], d[d.target.between("2022-01", "2023-12")],
            d[d.target >= "2024-01"])


def predict(fit, check):
    if fit.target.max() >= check.target.min():
        raise ValueError("拟合期必须早于评价期")
    out = check[["iso3", "target", "high", "y"]].copy()
    # M0 只按当月是否超过门槛查历史比例。
    out["M0"] = out.high.map(fit.groupby("high").y.mean())
    if out.M0.isna().any():
        raise ValueError("拟合期没有覆盖全部关注状态")
    for name, cols in {"A": A, "B": B}.items():
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000))
        model.fit(fit[cols], fit.y)
        out[name] = model.predict_proba(check[cols])[:, 1]
    for name in ["M0", "A", "B"]:
        out["loss_" + name] = (out[name] - out.y)**2
    out["gain"] = out.loss_A - out.loss_B
    return out


def scores(pred, stage):
    rows = []
    for name in ["M0", "A", "B"]:
        rows.append([stage, name, len(pred), pred["loss_" + name].mean(),
                     roc_auc_score(pred.y, pred[name])])
    return pd.DataFrame(rows, columns=["阶段", "模型", "样本数", "Brier", "ROC-AUC"])


def summarize(pred):
    return pd.Series({"样本数": len(pred), "高关注率": pred.y.mean(),
                      "Brier_A": pred.loss_A.mean(), "Brier_B": pred.loss_B.mean(),
                      "改善量": pred.gain.mean()})


def breakdown(pred):
    groups = {"整体": pred, "当月未高关注": pred[~pred.high], "当月已高关注": pred[pred.high]}
    by_state = pd.DataFrame({k: summarize(v) for k, v in groups.items()}).T
    monthly = pd.DataFrame({str(k): summarize(v) for k, v in pred.groupby("target")}).T
    for table in (by_state, monthly):
        table["样本数"] = table["样本数"].astype(int)
    return by_state, monthly


def chart(title, subtitle, demo=False):
    available = {f.name for f in font_manager.fontManager.ttflist}
    font = next((name for name in ["Microsoft YaHei", "SimHei", "PingFang SC",
                 "Noto Sans CJK SC", "Source Han Sans CN"] if name in available), "DejaVu Sans")
    plt.rcParams.update({"font.family": font, "axes.unicode_minus": False,
                         "font.size": 10, "text.color": "#1b3048"})
    fig, ax = plt.subplots(figsize=(10, 4.7))
    fig.subplots_adjust(left=.095, right=.966, bottom=.16, top=.76)
    fig.text(.065, .89, ("模拟数据  |  " if demo else "") + title, size=16, weight="bold")
    fig.text(.065, .81, subtitle, color="#53697d", size=10.5)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors="#52657a", pad=8)
    ax.grid(axis="y", color="#e2e9ef")
    ax.set_axisbelow(True)
    return fig, ax


def history_plot(d, demo=False):
    code = "D00" if demo else "USA"
    sub = d[(d.iso3 == code) & d.month.between("2019-01", "2021-12")]
    fig, ax = chart("01    搜索热度怎样越过高关注门槛？",
                    f"{code}   /   2019—2021 年      虚线是截至当月的 12 个月滚动第 75 百分位数", demo)
    x = np.arange(len(sub))
    ax.plot(x, sub.gt_btc, color="#165b88", lw=2.3, label="搜索热度")
    ax.plot(x, sub.q75, color="#ce683e", lw=2, ls="--", label="当月门槛")
    ax.set_xticks(x[::6], sub.month.astype(str).iloc[::6])
    ax.legend(frameon=False, loc="upper left", ncol=2)
    ax.set_ylim(0, sub.gt_btc.max()*1.3)
    if not demo:
        for i, offset in [(23, (-65, 12)), (24, (-65, 10))]:
            val = sub.gt_btc.iloc[i]
            ax.scatter(i, val, s=40, color="#165b88", zorder=4)
            ax.annotate(f"{sub.month.iloc[i]}  {val:.0f}", (i, val), xytext=offset,
                        textcoords="offset points", color="#165b88", size=9)
    return fig


def state_plot(train, demo=False):
    stats = train.groupby("high").y.agg(["size", "sum", "mean"])
    fig, ax = chart("02    当月的高关注状态会延续吗？",
                    "训练期   /   2016—2021 年      柱高为下一月高于同一门槛的样本比例", demo)
    bars = ax.bar(["当月未超过门槛", "当月已超过门槛"], stats["mean"], width=.46,
                  color=["#6594b2", "#08786a"])
    ax.set_xlim(-.65, 1.65)
    ax.set_ylim(0, 1.1)
    ax.yaxis.set_major_formatter(ticker.PercentFormatter(1))
    ax.bar_label(bars, labels=[f"{p:.2%}   ({n:,} / {k:,})"
                 for k, n, p in stats.itertuples(index=False, name=None)], padding=6, size=11)
    return fig


def gain_plot(monthly, demo=False):
    diff = monthly["改善量"] * 10000
    fig, ax = chart("03    加入地缘政治风险后，哪些月份预测更准？",
                    f"测试期   /   2024—2025 年      误差差值 × 10,000      绿色为改善（{(diff > 0).sum()} 个月），橙色为退步", demo)
    x = np.arange(len(diff))
    ax.bar(x, diff, color=np.where(diff > 0, "#08786a", "#cd6138"), width=.74)
    ax.axhline(0, color="#34485e", lw=1)
    ax.axvline(11.5, color="#acbbc8", ls="--", lw=1)
    ax.set_xticks(x, [str(int(s[-2:])) for s in diff.index])
    ax.set_xlim(-.75, len(x)-.25)
    for pos, yr in [(.25, "2024 年"), (.75, "2025 年")]:
        ax.text(pos, -.21, yr, ha="center", transform=ax.transAxes)
    lim = max(abs(diff).max(), .01)
    ax.set_ylim(min(diff.min(), 0) - .22*lim, max(diff.max(), 0) + .22*lim)
    for i in {diff.argmax(), diff.argmin()}:
        value = diff.iloc[i]
        ax.annotate(f"{value:+.2f}", (i, value), xytext=(0, 6 if value > 0 else -13),
                    textcoords="offset points", ha="center", weight="bold")
    return fig


def sensitivity(train, fit, test):
    # 筛选只依据训练期输入。保留主结果，额外检查大量零值的影响。
    zero_share = train.gt_btc.eq(0).groupby(train.iso3).mean()
    excluded = zero_share[zero_share > .5].index
    alt = predict(fit[~fit.iso3.isin(excluded)], test[~test.iso3.isin(excluded)])
    return list(excluded), summarize(alt)


def run(raw, output, demo=False):
    panel, daily = demo_data() if demo else read_data(raw)
    p, audit = clean_panel(panel)
    d = build_features(p, monthly_market(daily))
    audit["形成下月预测样本"] = len(d)
    train, valid, test = split_time(d)
    val = predict(train, valid)
    fit = pd.concat([train, valid], ignore_index=True)
    pred = predict(fit, test)
    metrics = pd.concat([scores(val, "验证"), scores(pred, "测试")], ignore_index=True)
    states, monthly = breakdown(pred)
    excluded, alt = sensitivity(train, fit, test)
    tables = output / "tables"
    figures = output / "figures"
    for path in [tables, figures]:
        path.mkdir(parents=True, exist_ok=True)
    for name, frame in {
        "sample": pd.Series(audit, name="行数").rename_axis("步骤").to_frame(),
        "scores": metrics.set_index("阶段"),
        "states": states.rename_axis("当月状态"),
        "months": monthly.rename_axis("目标月份"),
        "sensitivity": alt.to_frame().T.rename(index={0: ",".join(excluded) or "无"}).rename_axis("剔除地区"),
    }.items():
        frame.to_csv(tables / f"{name}.csv", encoding="utf-8-sig", float_format="%.10g")
    for name, fig in [("history", history_plot(d, demo)), ("states", state_plot(train, demo)),
                      ("gain", gain_plot(monthly, demo))]:
        fig.savefig(figures / f"{name}.png", dpi=180)
        plt.close(fig)
    print("模拟演示" if demo else "归档数据", "·", len(d), "条预测样本")
    print(metrics.to_string(index=False))
    print(states.to_string())
    print("B 改善的月份数", int((monthly["改善量"] > 0).sum()), "/", len(monthly))
    print("输出目录", output)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="比特币搜索热度预测")
    parser.add_argument("--demo", action="store_true", help="使用模拟数据，输出至 demo_output")
    parser.add_argument("--raw", type=Path, default=root / "data/raw", help="原始数据目录")
    args = parser.parse_args()
    if not args.demo and not all((args.raw / f).is_file() for f in (PANEL, PRICE)):
        parser.error("缺少原始文件。参阅 data/README.md 或运行 python attention.py --demo")
    run(args.raw, root / ("demo_output" if args.demo else "reports"), args.demo)
