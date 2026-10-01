INSERT INTO EDBWarehouse.dbo.Dim_Race (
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
    ISNULL(NULLIF(TRIM(Hondai), ''), N'無名のレース'),
    Kyori,
    TrackCD,
    CourseKubunCD,
    GradeCD,
    JyuryoCD,
    
    --Temporal split
    CASE 
        --Training
        WHEN TRY_CAST(
                CONCAT(
                    RIGHT(CONCAT('0000', CAST(Year AS VARCHAR(4))), 4), 
                    RIGHT(CONCAT('0000', CAST(MonthDay AS VARCHAR(4))), 4)
                ) 
                AS DATE
            ) < '2025-08-01' 
            THEN 'TRAIN'
        --Testing
        WHEN TRY_CAST(
                CONCAT(
                    RIGHT(CONCAT('0000', CAST(Year AS VARCHAR(4))), 4), 
                    RIGHT(CONCAT('0000', CAST(MonthDay AS VARCHAR(4))), 4)
                ) 
                AS DATE
            ) < '2026-01-01' 
            THEN 'TEST'
        
        --Rest of the data is verification
        ELSE 'VERIFY' 
    END AS Data_Usage_Type
FROM everydb.dbo.N_RACE
WHERE DataKubun = '7' --Finalized race results only
GROUP BY Year, MonthDay, JyoCD, RaceNum, Hondai, Kyori, TrackCD, CourseKubunCD, GradeCD, JyuryoCD;