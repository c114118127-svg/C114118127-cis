import numpy as np
import pandas as pd

RANDOM_SEED = 42  # 固定 seed，任何隨機步驟都要用它，確保可重現
np.random.seed(RANDOM_SEED)


def main() -> None:
    input_path = "credit-dirty.csv"
    output_path = "credit-clean.csv"

    df_raw = pd.read_csv(input_path)
    n_before = len(df_raw)

    # 1. 排除缺少識別碼 ID 的列
    missing_id_mask = df_raw["ID"].isna()
    n_missing_id = int(missing_id_mask.sum())
    df = df_raw[~missing_id_mask].copy()
    df["ID"] = df["ID"].astype(np.int64)

    # 2. 依 ID 去重（保留第一筆重複紀錄）
    n_before_dedup = len(df)
    df = df.drop_duplicates(subset=["ID"], keep="first").copy()
    n_dup_id = int(n_before_dedup - len(df))

    n_excluded = n_missing_id + n_dup_id
    n_after = len(df)

    # 3. 清洗 AGE：將 'unknown' 與負數 '-1' 轉為缺失值，轉為可空整數 Int64
    age_numeric = pd.to_numeric(
        df["AGE"].replace({"unknown": np.nan, "-1": np.nan}),
        errors="coerce",
    )
    df["AGE"] = age_numeric.astype("Int64")

    # 4. 清洗 MARITAL_STATUS：將 '??' 轉為缺失值
    df["MARITAL_STATUS"] = df["MARITAL_STATUS"].replace({"??": np.nan})

    # 5. 清洗 PAY_0：將 'late' 轉為 '1'（代表逾期至少一期），轉為可空整數 Int64
    df["PAY_0"] = pd.to_numeric(
        df["PAY_0"].replace({"late": "1"}),
        errors="coerce",
    ).astype("Int64")

    # 6. 保留 BILL_AMT1 數值型態（float64），保留既有空值不虛構補值
    df["BILL_AMT1"] = pd.to_numeric(df["BILL_AMT1"], errors="coerce")

    # 7. 保留 default 為整數 int64（合法值為 0 與 1）
    df["default"] = df["default"].astype(np.int64)

    # 8. 清洗 signup_at：將 'not-a-date' 轉為空值，其餘統一轉為 ISO 8601 UTC 字串
    parsed_signup = pd.to_datetime(
        df["signup_at"].replace({"not-a-date": np.nan}),
        format="mixed",
        utc=True,
        errors="coerce",
    )
    df["signup_at"] = parsed_signup.dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    # 9. 保留 LEAK_FUTURE_DEFAULT 欄位（與 default 高度洩漏，建模前需於特徵工程剔除，此處依規定保留）
    df["LEAK_FUTURE_DEFAULT"] = df["LEAK_FUTURE_DEFAULT"].astype(np.int64)

    # 輸出檔案必須包含 ID, PAY_0, default，其他欄位也要留著
    df.to_csv(output_path, index=False)

    # 印出處理摘要與各欄空值統計
    total_cells = df.shape[0] * df.shape[1]
    total_na = int(df.isna().sum().sum())
    overall_missing_rate = (total_na / total_cells * 100) if total_cells > 0 else 0.0

    print(f"處理前總列數: {n_before}")
    print(f"處理後總列數: {n_after}")
    print(f"被排除總列數: {n_excluded} (缺漏 ID: {n_missing_id} 筆, 重複 ID: {n_dup_id} 筆)")
    print(f"整體儲存格缺值率 (全欄位): {total_na}/{total_cells} ({overall_missing_rate:.2f}%)")
    for col in df.columns:
        na_cnt = int(df[col].isna().sum())
        na_pct = (na_cnt / n_after * 100) if n_after > 0 else 0.0
        print(f"  - {col}: {na_cnt}/{n_after} ({na_pct:.2f}%)")


if __name__ == "__main__":
    main()
