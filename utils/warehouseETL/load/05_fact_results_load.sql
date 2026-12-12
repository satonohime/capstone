USE [EDBWarehouse];
GO

CREATE OR ALTER PROCEDURE [dbo].[usp_Load_Fact_Results]
    @FullRebuild BIT = 0
AS
BEGIN
    SET NOCOUNT ON;
    SET XACT_ABORT ON;

    DECLARE @RowsUpdated INT = 0;
    DECLARE @RowsInserted INT = 0;

    -- Auto-trigger full rebuild mode if the table is currently empty
    IF @FullRebuild = 0 AND NOT EXISTS (SELECT 1 FROM [dbo].[Fact_Results])
    BEGIN
        PRINT '[Fact_Results] Table is empty; auto-switching to FULL REBUILD.';
        SET @FullRebuild = 1;
    END;
    -- =================================================================
    -- PHASE A: PRE-LOAD INDEX & TABLE PREPARATION
    -- =================================================================
    IF @FullRebuild = 1
    BEGIN
        PRINT '[Fact_Results] Mode: FULL REBUILD (dropping covering indexes & truncating table)...';

        IF EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Fact_Results]') AND name = 'IX_Fact_Results_Horse')
            DROP INDEX IX_Fact_Results_Horse ON [dbo].[Fact_Results];
        IF EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Fact_Results]') AND name = 'IX_Fact_Results_Jockey')
            DROP INDEX IX_Fact_Results_Jockey ON [dbo].[Fact_Results];
        IF EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Fact_Results]') AND name = 'IX_Fact_Results_Trainer')
            DROP INDEX IX_Fact_Results_Trainer ON [dbo].[Fact_Results];

        TRUNCATE TABLE [dbo].[Fact_Results];
    END
    ELSE
    BEGIN
        PRINT '[Fact_Results] Mode: INCREMENTAL WEEKLY UPDATE';
    END;

    -- =================================================================
    -- STEP 1: SINGLE-SCAN STAGING & SURROGATE KEY RESOLUTION (#Stage_Fact)
    -- =================================================================
    IF OBJECT_ID('tempdb..#Stage_Fact') IS NOT NULL DROP TABLE #Stage_Fact;

    SELECT 
        r.Race_SK,
        ISNULL(h.Horse_SK, 0)   AS Horse_SK,
        ISNULL(j.Jockey_SK, 0)  AS Jockey_SK,
        ISNULL(t.Trainer_SK, 0) AS Trainer_SK,
        
        TRY_CAST(ur.Wakuban AS TINYINT) AS Wakuban,
        TRY_CAST(ur.Umaban AS TINYINT)  AS Umaban,
        
        -- Target Finish Classification (Scratch = NULL, DNF/DQ = 99, Finish = 1-18)
        CASE 
            WHEN ur.IJyoCD IN ('1', '2', '3') THEN NULL
            WHEN ur.IJyoCD IN ('4', '5', '6') THEN 99
            ELSE TRY_CAST(ur.KakuteiJyuni AS SMALLINT)
        END AS KakuteiJyuni,
        
        ISNULL(ur.IJyoCD, '0') AS FinishStatusCD,
        
        -- Atomic Time-to-Seconds Parse ('mssst' -> Total Seconds)
        CASE 
            WHEN ur.IJyoCD = '0' 
             AND TRY_CAST(ur.Time AS INT) > 0 
             AND LEN(LTRIM(RTRIM(ur.Time))) = 4
            THEN (TRY_CAST(SUBSTRING(ur.Time, 1, 1) AS DECIMAL(6,2)) * 60.0)
               + TRY_CAST(SUBSTRING(ur.Time, 2, 2) AS DECIMAL(6,2))
               + (TRY_CAST(SUBSTRING(ur.Time, 4, 1) AS DECIMAL(6,2)) / 10.0)
            ELSE NULL 
        END AS Time_Seconds,
        
        -- Sectional Closing 3F Pace (in seconds)
        CASE 
            WHEN TRY_CAST(ur.HaronTimeL3 AS SMALLINT) BETWEEN 100 AND 998 
            THEN TRY_CAST(ur.HaronTimeL3 AS DECIMAL(4,1)) / 10.0 
            ELSE NULL 
        END AS HaronTimeL3,
        
        -- Physical Weights & Odds
        ISNULL(TRY_CAST(ur.Futan AS DECIMAL(4,1)) / 10.0, 0.0) AS Futan,
        NULLIF(TRY_CAST(ur.BaTaijyu AS SMALLINT), 999) AS BaTaijyu,
        NULLIF(TRY_CAST(ur.ZogenSa AS SMALLINT), 999)  AS ZogenSa,
        TRY_CAST(ur.Odds AS DECIMAL(6,1)) / 10.0       AS Odds,
        TRY_CAST(ur.Ninki AS TINYINT)                  AS Ninki,
        
        -- Running Tactics & Equipment
        NULLIF(ur.KyakusituKubun, '0') AS KyakusituKubun,
        NULLIF(ur.Blinker, '0')        AS Blinker,
        
        -- Corner Positions
        NULLIF(TRY_CAST(ur.Jyuni1c AS TINYINT), 0) AS Jyuni1c,
        NULLIF(TRY_CAST(ur.Jyuni2c AS TINYINT), 0) AS Jyuni2c,
        NULLIF(TRY_CAST(ur.Jyuni3c AS TINYINT), 0) AS Jyuni3c,
        NULLIF(TRY_CAST(ur.Jyuni4c AS TINYINT), 0) AS Jyuni4c,
        
        -- JRA Data Mining Predictions
        NULLIF(ur.DMKubun, '0') AS DM_Kubun,
        
        -- DM Predicted Time (Length 5: mss + 2 decimal places)
        CASE 
            WHEN ur.DMTime IS NOT NULL 
             AND LEN(LTRIM(RTRIM(ur.DMTime))) = 5
             AND TRY_CAST(LTRIM(RTRIM(ur.DMTime)) AS INT) > 0
             AND LTRIM(RTRIM(ur.DMTime)) <> '00000'
            THEN 
                (TRY_CAST(SUBSTRING(LTRIM(RTRIM(ur.DMTime)), 1, 1) AS DECIMAL(6,2)) * 60.0)
              + (TRY_CAST(SUBSTRING(LTRIM(RTRIM(ur.DMTime)), 2, 2) AS DECIMAL(6,2)))
              + (TRY_CAST(SUBSTRING(LTRIM(RTRIM(ur.DMTime)), 4, 2) AS DECIMAL(6,2)) / 100.0)
            ELSE NULL 
        END AS DM_Time_Seconds,

        NULLIF(TRY_CAST(ur.DMJyuni AS TINYINT), 0) AS DM_Jyuni,
        
        -- DMGosaP and DMGosaM scaled to 2 decimal places
        TRY_CAST(ur.DMGosaP AS DECIMAL(5,2)) / 100.0 AS DM_GosaP,
        TRY_CAST(ur.DMGosaM AS DECIMAL(5,2)) / 100.0 AS DM_GosaM
    INTO #Stage_Fact
    FROM [everydb].[dbo].[N_UMA_RACE] ur
    INNER JOIN [dbo].[Dim_Race] r 
        ON  ur.Year     = r.Year 
        AND ur.MonthDay = r.MonthDay 
        AND ur.JyoCD    = r.JyoCD 
        AND ur.Kaiji    = r.Kaiji 
        AND ur.Nichiji  = r.Nichiji 
        AND ur.RaceNum  = r.RaceNum
    LEFT JOIN [dbo].[Dim_Horse] h 
        ON LTRIM(RTRIM(ur.KettoNum)) = h.KettoNum
    LEFT JOIN [dbo].[Dim_Jockey] j 
        ON CAST(ur.KisyuCode AS CHAR(5)) = j.KisyuCode
    LEFT JOIN [dbo].[Dim_Trainer] t 
        ON CAST(ur.ChokyosiCode AS CHAR(5)) = t.ChokyosiCode
    WHERE ur.Year >= '2010'
      AND TRY_CAST(ur.Umaban AS TINYINT) BETWEEN 1 AND 18;

    CREATE UNIQUE CLUSTERED INDEX CIX_Stage_Fact ON #Stage_Fact (Race_SK, Umaban);

    -- =================================================================
    -- STEP 2: CHANGE-DETECTED UPDATE & ORDERED INSERT INTO FACT_RESULTS
    -- =================================================================
    IF @FullRebuild = 0
    BEGIN
        UPDATE target
        SET 
            target.Horse_SK        = src.Horse_SK,
            target.Jockey_SK       = src.Jockey_SK,
            target.Trainer_SK      = src.Trainer_SK,
            target.Wakuban         = src.Wakuban,
            target.KakuteiJyuni    = src.KakuteiJyuni,
            target.FinishStatusCD  = src.FinishStatusCD,
            target.Time_Seconds    = src.Time_Seconds,
            target.HaronTimeL3     = src.HaronTimeL3,
            target.Futan           = src.Futan,
            target.BaTaijyu        = src.BaTaijyu,
            target.ZogenSa         = src.ZogenSa,
            target.Odds            = src.Odds,
            target.Ninki           = src.Ninki,
            target.KyakusituKubun  = src.KyakusituKubun,
            target.Blinker         = src.Blinker,
            target.Jyuni1c         = src.Jyuni1c,
            target.Jyuni2c         = src.Jyuni2c,
            target.Jyuni3c         = src.Jyuni3c,
            target.Jyuni4c         = src.Jyuni4c,
            target.DM_Kubun        = src.DM_Kubun,
            target.DM_Time_Seconds = src.DM_Time_Seconds,
            target.DM_Jyuni        = src.DM_Jyuni,
            target.DM_GosaP        = src.DM_GosaP,
            target.DM_GosaM        = src.DM_GosaM,
            target.Updated_Timestamp = GETDATE()
        FROM [dbo].[Fact_Results] target
        INNER JOIN #Stage_Fact src 
            ON  target.Race_SK = src.Race_SK 
            AND target.Umaban  = src.Umaban
        WHERE target.Horse_SK <> src.Horse_SK
           OR target.Jockey_SK <> src.Jockey_SK
           OR target.Trainer_SK <> src.Trainer_SK
           OR ISNULL(target.Wakuban, 255) <> ISNULL(src.Wakuban, 255)
           OR ISNULL(target.KakuteiJyuni, -1) <> ISNULL(src.KakuteiJyuni, -1)
           OR target.FinishStatusCD <> src.FinishStatusCD
           OR ISNULL(target.Time_Seconds, -1.00) <> ISNULL(src.Time_Seconds, -1.00)
           OR ISNULL(target.HaronTimeL3, -1.0) <> ISNULL(src.HaronTimeL3, -1.0)
           OR target.Futan <> src.Futan
           OR ISNULL(target.BaTaijyu, -1) <> ISNULL(src.BaTaijyu, -1)
           OR ISNULL(target.ZogenSa, -999) <> ISNULL(src.ZogenSa, -999)
           OR ISNULL(target.Odds, -1.0) <> ISNULL(src.Odds, -1.0)
           OR ISNULL(target.Ninki, 255) <> ISNULL(src.Ninki, 255)
           OR ISNULL(target.KyakusituKubun, '') <> ISNULL(src.KyakusituKubun, '')
           OR ISNULL(target.Blinker, '') <> ISNULL(src.Blinker, '')
           OR ISNULL(target.Jyuni1c, 255) <> ISNULL(src.Jyuni1c, 255)
           OR ISNULL(target.Jyuni2c, 255) <> ISNULL(src.Jyuni2c, 255)
           OR ISNULL(target.Jyuni3c, 255) <> ISNULL(src.Jyuni3c, 255)
           OR ISNULL(target.Jyuni4c, 255) <> ISNULL(src.Jyuni4c, 255)
           OR ISNULL(target.DM_Kubun, '') <> ISNULL(src.DM_Kubun, '')
           OR ISNULL(target.DM_Time_Seconds, -1.00) <> ISNULL(src.DM_Time_Seconds, -1.00)
           OR ISNULL(target.DM_Jyuni, 255) <> ISNULL(src.DM_Jyuni, 255)
           OR ISNULL(target.DM_GosaP, -1.00) <> ISNULL(src.DM_GosaP, -1.00)
           OR ISNULL(target.DM_GosaM, -1.00) <> ISNULL(src.DM_GosaM, -1.00);

        SET @RowsUpdated = @@ROWCOUNT;
    END;

    INSERT INTO [dbo].[Fact_Results] WITH (TABLOCK) (
        Race_SK, Horse_SK, Jockey_SK, Trainer_SK,
        Wakuban, Umaban, KakuteiJyuni, FinishStatusCD,
        Time_Seconds, HaronTimeL3, Futan, BaTaijyu, ZogenSa, Odds, Ninki,
        KyakusituKubun, Blinker,
        Jyuni1c, Jyuni2c, Jyuni3c, Jyuni4c,
        DM_Kubun, DM_Time_Seconds, DM_Jyuni, DM_GosaP, DM_GosaM
    )
    SELECT 
        sf.Race_SK, sf.Horse_SK, sf.Jockey_SK, sf.Trainer_SK,
        sf.Wakuban, sf.Umaban, sf.KakuteiJyuni, sf.FinishStatusCD,
        sf.Time_Seconds, sf.HaronTimeL3, sf.Futan, sf.BaTaijyu, sf.ZogenSa, sf.Odds, sf.Ninki,
        sf.KyakusituKubun, sf.Blinker,
        sf.Jyuni1c, sf.Jyuni2c, sf.Jyuni3c, sf.Jyuni4c,
        sf.DM_Kubun, sf.DM_Time_Seconds, sf.DM_Jyuni, sf.DM_GosaP, sf.DM_GosaM
    FROM #Stage_Fact sf
    WHERE NOT EXISTS (
        SELECT 1 FROM [dbo].[Fact_Results] f 
        WHERE f.Race_SK = sf.Race_SK 
          AND f.Umaban  = sf.Umaban
    )
    ORDER BY sf.Race_SK, sf.Umaban;

    SET @RowsInserted = @@ROWCOUNT;
    PRINT CONCAT('[Fact_Results] Load Complete -> Updated: ', @RowsUpdated, ', Inserted: ', @RowsInserted);

    DROP TABLE #Stage_Fact;

    -- =================================================================
    -- PHASE B: ENSURE ALL 3 COVERING ANALYTICS INDEXES EXIST
    -- =================================================================
    IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Fact_Results]') AND name = 'IX_Fact_Results_Horse')
        CREATE NONCLUSTERED INDEX IX_Fact_Results_Horse 
        ON [dbo].[Fact_Results] (Horse_SK, Race_SK) 
        INCLUDE (KakuteiJyuni, Time_Seconds, HaronTimeL3, Odds);

    IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Fact_Results]') AND name = 'IX_Fact_Results_Jockey')
        CREATE NONCLUSTERED INDEX IX_Fact_Results_Jockey 
        ON [dbo].[Fact_Results] (Jockey_SK, Race_SK) 
        INCLUDE (KakuteiJyuni, Odds);

    IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Fact_Results]') AND name = 'IX_Fact_Results_Trainer')
        CREATE NONCLUSTERED INDEX IX_Fact_Results_Trainer 
        ON [dbo].[Fact_Results] (Trainer_SK, Race_SK) 
        INCLUDE (KakuteiJyuni, Odds);

    IF @FullRebuild = 0
        UPDATE STATISTICS [dbo].[Fact_Results];
END;
GO