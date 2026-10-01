CREATE VIEW v_ML_Training_Data AS
SELECT 
    f.Race_SK,
    f.Horse_SK,
    JockeyCode,
    Umaban,
    KakuteiJyuni,
    Time_Seconds,
    BaTaijyu,
    ZogenSa,
    Futan,
    Ninki,
    f.Data_Usage_Type
FROM fact_results f
LEFT JOIN dim_horse h ON f.Horse_SK = h.Horse_SK
LEFT JOIN dim_race r ON f.Race_SK = r.Race_SK;