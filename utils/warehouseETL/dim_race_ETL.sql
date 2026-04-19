INSERT INTO EDB2Warehouse.dbo.Dim_Race (
    RaceID_Full,
    Year,
    MonthDay,
    JyoCD,
    RaceNum,
    RaceName,
    Distance,
    TrackCode,
    CourseKubunCode,
    GradeCode,
    WeightCode,
    Data_Usage_Type
)
SELECT 
    -- Create a unique string ID for easy reference
    CONCAT(Year, MonthDay, JyoCD, RaceNum),
    CAST(Year AS INT),
    MonthDay,
    JyoCD,
    CAST(RaceNum AS INT),
    
    --handle empty strings
    ISNULL(NULLIF(TRIM(Hondai), ''), N'無名のレース'),
    TrackCD,
    CourseKubunCD,
    GradeCD,
    JyuryoCD,
    
    --Temporal split
    CASE 
        --Training
        WHEN TRY_CAST(CONCAT([Year], RIGHT('00' + CAST([Month] AS VARCHAR), 2), RIGHT('00' + CAST([Day] AS VARCHAR), 2)) AS DATE) < '2025-08-01' 
            THEN 'TRAIN'
        
        --Testing
        WHEN TRY_CAST(CONCAT([Year], RIGHT('00' + CAST([Month] AS VARCHAR), 2), RIGHT('00' + CAST([Day] AS VARCHAR), 2)) AS DATE) < '2026-01-01' 
            THEN 'TEST'
        
        --Rest of the data is verification
        ELSE 'VERIFY' 
    END AS Data_Usage_Type
FROM everydb2.dbo.N_RACE
WHERE DataKubun = '7' --Finalized race results only
GROUP BY Year, MonthDay, JyoCD, RaceNum, Hondai, Kyori, TrackCD, CourseKubunCD, GradeCD, JyuryoCD;