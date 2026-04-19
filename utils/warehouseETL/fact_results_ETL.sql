INSERT INTO EDB2Warehouse.dbo.Fact_Results (
    Race_SK,
    Horse_SK,
    JockeyCode,
    Umaban,
    KakuteiJyuni,
    Time_Seconds,
    BaTaijyu,
    ZogenSa,
    Futan,
    Ninki,
    Data_Usage_Type
)
SELECT 
    dr.Race_SK,
    dh.Horse_SK,
    ur.KisyuCode,
    CAST(ur.Umaban AS INT),
    -- Finish position (Handle non-finishers like '00' as NULL or a high number)
    CASE 
        --If it's a valid rank (1-18), keep it
        WHEN CAST(ur.KakuteiJyuni AS INT) > 0 THEN CAST(ur.KakuteiJyuni AS INT)
        --If it's 0 but the horse actually ran (DNF/DSQ), set to 99
        WHEN CAST(ur.KakuteiJyuni AS INT) = 0 AND ur.IjyoCD IN ('4', '5', '6', '7') THEN 99
        --Otherwise, it's a scratch/withdrawal, map to NULL
        ELSE NULL 
    END AS KakuteiJyuni,
    
    -- Time Conversion to seconds
    NULLIF(CAST(ur.Time AS DECIMAL(6,1)), 0), 
    
    CAST(NULLIF(TRIM(ur.BaTaijyu), '') AS INT),
    CAST(NULLIF(TRIM(ur.ZogenSa), '') AS INT),
    CAST(ur.Futan AS DECIMAL(4,1)),
    CAST(NULLIF(TRIM(ur.Ninki), '') AS INT),
    
    --Use same split from Dim_Race
    dr.Data_Usage_Type

FROM everydb2.dbo.N_UMA_RACE ur
INNER JOIN EDB2Warehouse.dbo.Dim_Race dr 
    ON ur.Year = dr.Year 
    AND ur.MonthDay = dr.MonthDay 
    AND ur.JyoCD = dr.JyoCD 
    AND ur.RaceNum = dr.RaceNum
INNER JOIN EDB2Warehouse.dbo.Dim_Horse dh 
    ON ur.KettoNum = dh.KettoNum
WHERE ur.DataKubun = '7'; --Only finalized results