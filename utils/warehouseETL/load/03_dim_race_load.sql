USE [EDBWarehouse];
GO

CREATE OR ALTER PROCEDURE [dbo].[usp_Load_Dim_Race]
    @FullRebuild BIT = 0
AS
BEGIN
    SET NOCOUNT ON;
    SET XACT_ABORT ON;

    DECLARE @RowsUpdated INT = 0;
    DECLARE @RowsInserted INT = 0;

    -- Auto-trigger full rebuild mode if the table is currently empty
    IF @FullRebuild = 0 AND NOT EXISTS (SELECT 1 FROM [dbo].[Dim_Race])
        SET @FullRebuild = 1;

    -- =================================================================
    -- PHASE A: PRE-LOAD INDEX & TABLE PREPARATION
    -- =================================================================
    IF @FullRebuild = 1
    BEGIN
        PRINT '[Dim_Race] Mode: FULL REBUILD (dropping downstream indexes & truncating table)...';

        IF EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Dim_Race]') AND name = 'IX_Dim_Race_Date_Track')
            DROP INDEX IX_Dim_Race_Date_Track ON [dbo].[Dim_Race];
        IF EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Dim_Race]') AND name = 'IX_Dim_Race_Conditions')
            DROP INDEX IX_Dim_Race_Conditions ON [dbo].[Dim_Race];
        IF EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Dim_Race]') AND name = 'IX_Dim_Race_Weather_Track')
            DROP INDEX IX_Dim_Race_Weather_Track ON [dbo].[Dim_Race];

        TRUNCATE TABLE [dbo].[Dim_Race];
    END
    ELSE
    BEGIN
        PRINT '[Dim_Race] Mode: INCREMENTAL WEEKLY UPDATE';
    END;

    -- Ensure the pipeline-critical unique natural key index exists before Step 2
    IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Dim_Race]') AND name = 'UQ_Dim_Race_NaturalKey')
        CREATE UNIQUE NONCLUSTERED INDEX UQ_Dim_Race_NaturalKey 
        ON [dbo].[Dim_Race] (Year, MonthDay, JyoCD, Kaiji, Nichiji, RaceNum);

    -- =================================================================
    -- STEP 1: SINGLE-SCAN STAGING & DATA SANITIZATION (#Stage_Race)
    -- =================================================================
    IF OBJECT_ID('tempdb..#Stage_Race') IS NOT NULL DROP TABLE #Stage_Race;

    SELECT 
        r.Year,
        r.MonthDay,
        r.JyoCD,
        r.Kaiji,
        r.Nichiji,
        r.RaceNum,
        
        -- Atomic ISO Style 112 Date Parse
        TRY_CONVERT(DATE, r.Year + r.MonthDay, 112) AS RaceDate,

        -- Code columns left as is
        NULLIF(r.YoubiCD, '0') AS YoubiCD,
        
        -- Single-pass time parse
        TRY_CONVERT(TIME(0), STUFF(RIGHT('0000' + LTRIM(RTRIM(r.HassoTime)), 4), 3, 0, ':')) AS HassoTime,

        NULLIF(LTRIM(RTRIM(r.TokuNum)), '0000') AS TokuNum,
        CAST(LTRIM(RTRIM(r.Hondai)) AS NVARCHAR(60)) AS Hondai,
        CAST(NULLIF(LTRIM(RTRIM(r.Fukudai)), '') AS NVARCHAR(60)) AS Fukudai,
        CAST(NULLIF(LTRIM(RTRIM(r.Kakko)), '') AS NVARCHAR(60)) AS Kakko,
        NULLIF(LTRIM(RTRIM(r.HondaiEng)), '') AS HondaiEng,
        NULLIF(LTRIM(RTRIM(r.FukudaiEng)), '') AS FukudaiEng,
        NULLIF(LTRIM(RTRIM(r.KakkoEng)), '') AS KakkoEng,
        CAST(NULLIF(LTRIM(RTRIM(r.Ryakusyo10)), '') AS NVARCHAR(20)) AS Ryakusyo10,
        CAST(NULLIF(LTRIM(RTRIM(r.Ryakusyo6)), '') AS NVARCHAR(12)) AS Ryakusyo6,
        CAST(NULLIF(LTRIM(RTRIM(r.Ryakusyo3)), '') AS NVARCHAR(6)) AS Ryakusyo3,
        NULLIF(r.Kubun, '0') AS Kubun,
        NULLIF(LTRIM(RTRIM(r.Nkai)), '000') AS Nkai,

        -- Condition & Classification Codes (Preserved As Is)
        NULLIF(r.GradeCD, ' ') AS GradeCD,
        NULLIF(r.SyubetuCD, '00') AS SyubetuCD,
        NULLIF(r.KigoCD, '000') AS KigoCD,
        NULLIF(r.JyuryoCD, '0') AS JyuryoCD,
        NULLIF(r.JyokenCD1, '000') AS JyokenCD1,
        NULLIF(r.JyokenCD2, '000') AS JyokenCD2,
        NULLIF(r.JyokenCD3, '000') AS JyokenCD3,
        NULLIF(r.JyokenCD4, '000') AS JyokenCD4,
        NULLIF(r.JyokenCD5, '000') AS JyokenCD5,

        -- Course Specifications
        TRY_CAST(r.Kyori AS SMALLINT) AS Kyori,
        r.TrackCD,
        NULLIF(r.CourseKubunCD, '  ') AS CourseKubunCD,

        -- Purse Values (本賞金 parsed as integer thousands JPY)
        ISNULL(TRY_CAST(r.Honsyokin1 AS INT), 0) AS Honsyokin1,
        ISNULL(TRY_CAST(r.Honsyokin2 AS INT), 0) AS Honsyokin2,
        ISNULL(TRY_CAST(r.Honsyokin3 AS INT), 0) AS Honsyokin3,
        ISNULL(TRY_CAST(r.Honsyokin4 AS INT), 0) AS Honsyokin4,
        ISNULL(TRY_CAST(r.Honsyokin5 AS INT), 0) AS Honsyokin5,

        -- Added Money (付加賞金 parsed as integer thousands JPY)
        ISNULL(TRY_CAST(r.Fukasyokin1 AS INT), 0) AS Fukasyokin1,
        ISNULL(TRY_CAST(r.Fukasyokin2 AS INT), 0) AS Fukasyokin2,
        ISNULL(TRY_CAST(r.Fukasyokin3 AS INT), 0) AS Fukasyokin3,
        ISNULL(TRY_CAST(r.Fukasyokin4 AS INT), 0) AS Fukasyokin4,
        ISNULL(TRY_CAST(r.Fukasyokin5 AS INT), 0) AS Fukasyokin5,

        -- Sectional Pace Dynamics
        p.HaronTimeS3,
        p.HaronTimeL3,
        p.Pace_Delta,

        -- Corner Passing Positions & Pass Count
        c.Corner1,
        c.Corner2,
        c.Corner3,
        c.Corner4,
        c.Syukaisu1,
        c.Syukaisu2,
        c.Syukaisu3,
        c.Syukaisu4,
        tc.TotalCorners,

        -- Environmental & Starter Attributes (Codes Preserved As Is)
        NULLIF(r.TenkoCD, '0') AS TenkoCD,
        NULLIF(r.SibaBabaCD, '0') AS SibaBabaCD,
        NULLIF(r.DirtBabaCD, '0') AS DirtBabaCD,
        TRY_CAST(r.TorokuTosu AS TINYINT) AS TorokuTosu,
        TRY_CAST(r.SyussoTosu AS TINYINT) AS SyussoTosu,
        TRY_CAST(r.NyusenTosu AS TINYINT) AS NyusenTosu
    INTO #Stage_Race
    FROM [everydb].[dbo].[N_RACE] r
    CROSS APPLY (
        SELECT 
            s3 AS HaronTimeS3,
            l3 AS HaronTimeL3,
            s3 - l3 AS Pace_Delta
        FROM (
            SELECT 
                CASE WHEN TRY_CAST(r.HaronTimeS3 AS SMALLINT) BETWEEN 100 AND 998 
                     THEN TRY_CAST(r.HaronTimeS3 AS DECIMAL(4,1)) / 10.0 END AS s3,
                CASE WHEN TRY_CAST(r.HaronTimeL3 AS SMALLINT) BETWEEN 100 AND 998 
                     THEN TRY_CAST(r.HaronTimeL3 AS DECIMAL(4,1)) / 10.0 END AS l3
        ) raw_pace
    ) p
    CROSS APPLY (
        SELECT 
            NULLIF(TRY_CAST(r.Corner1 AS TINYINT), 0) AS Corner1,
            NULLIF(TRY_CAST(r.Corner2 AS TINYINT), 0) AS Corner2,
            NULLIF(TRY_CAST(r.Corner3 AS TINYINT), 0) AS Corner3,
            NULLIF(TRY_CAST(r.Corner4 AS TINYINT), 0) AS Corner4,
            NULLIF(TRY_CAST(r.Syukaisu1 AS TINYINT), 0) AS Syukaisu1,
            NULLIF(TRY_CAST(r.Syukaisu2 AS TINYINT), 0) AS Syukaisu2,
            NULLIF(TRY_CAST(r.Syukaisu3 AS TINYINT), 0) AS Syukaisu3,
            NULLIF(TRY_CAST(r.Syukaisu4 AS TINYINT), 0) AS Syukaisu4
    ) c
    CROSS APPLY (
        SELECT 
            CAST(
                ISNULL(CASE WHEN c.Corner1 IS NOT NULL THEN ISNULL(c.Syukaisu1, 1) ELSE 0 END, 0) +
                ISNULL(CASE WHEN c.Corner2 IS NOT NULL THEN ISNULL(c.Syukaisu2, 1) ELSE 0 END, 0) +
                ISNULL(CASE WHEN c.Corner3 IS NOT NULL THEN ISNULL(c.Syukaisu3, 1) ELSE 0 END, 0) +
                ISNULL(CASE WHEN c.Corner4 IS NOT NULL THEN ISNULL(c.Syukaisu4, 1) ELSE 0 END, 0) 
            AS TINYINT) AS TotalCorners
    ) tc
    WHERE r.JyoCD BETWEEN '01' AND '10'
      AND r.Year >= '2010';

    CREATE UNIQUE CLUSTERED INDEX CIX_Stage_Race 
    ON #Stage_Race (Year, MonthDay, JyoCD, Kaiji, Nichiji, RaceNum);

    -- =================================================================
    -- STEP 2: CHANGE-DETECTED UPDATE & BULK INSERT INTO DIM_RACE
    -- =================================================================
    IF @FullRebuild = 0
    BEGIN
        UPDATE target
        SET 
            target.RaceDate = src.RaceDate,
            target.YoubiCD = src.YoubiCD,
            target.HassoTime = src.HassoTime,
            target.TokuNum = src.TokuNum,
            target.Hondai = src.Hondai,
            target.Fukudai = src.Fukudai,
            target.Kakko = src.Kakko,
            target.HondaiEng = src.HondaiEng,
            target.FukudaiEng = src.FukudaiEng,
            target.KakkoEng = src.KakkoEng,
            target.Ryakusyo10 = src.Ryakusyo10,
            target.Ryakusyo6 = src.Ryakusyo6,
            target.Ryakusyo3 = src.Ryakusyo3,
            target.Kubun = src.Kubun,
            target.Nkai = src.Nkai,
            target.GradeCD = src.GradeCD,
            target.SyubetuCD = src.SyubetuCD,
            target.KigoCD = src.KigoCD,
            target.JyuryoCD = src.JyuryoCD,
            target.JyokenCD1 = src.JyokenCD1,
            target.JyokenCD2 = src.JyokenCD2,
            target.JyokenCD3 = src.JyokenCD3,
            target.JyokenCD4 = src.JyokenCD4,
            target.JyokenCD5 = src.JyokenCD5,
            target.Kyori = src.Kyori,
            target.TrackCD = src.TrackCD,
            target.CourseKubunCD = src.CourseKubunCD,
            target.Honsyokin1 = src.Honsyokin1,
            target.Honsyokin2 = src.Honsyokin2,
            target.Honsyokin3 = src.Honsyokin3,
            target.Honsyokin4 = src.Honsyokin4,
            target.Honsyokin5 = src.Honsyokin5,
            target.Fukasyokin1 = src.Fukasyokin1,
            target.Fukasyokin2 = src.Fukasyokin2,
            target.Fukasyokin3 = src.Fukasyokin3,
            target.Fukasyokin4 = src.Fukasyokin4,
            target.Fukasyokin5 = src.Fukasyokin5,
            target.HaronTimeS3 = src.HaronTimeS3,
            target.HaronTimeL3 = src.HaronTimeL3,
            target.Pace_Delta = src.Pace_Delta,
            target.Corner1 = src.Corner1,
            target.Corner2 = src.Corner2,
            target.Corner3 = src.Corner3,
            target.Corner4 = src.Corner4,
            target.Syukaisu1 = src.Syukaisu1,
            target.Syukaisu2 = src.Syukaisu2,
            target.Syukaisu3 = src.Syukaisu3,
            target.Syukaisu4 = src.Syukaisu4,
            target.TotalCorners = src.TotalCorners,
            target.TenkoCD = src.TenkoCD,
            target.SibaBabaCD = src.SibaBabaCD,
            target.DirtBabaCD = src.DirtBabaCD,
            target.TorokuTosu = src.TorokuTosu,
            target.SyussoTosu = src.SyussoTosu,
            target.NyusenTosu = src.NyusenTosu,
            target.Updated_Timestamp = GETDATE()
        FROM [dbo].[Dim_Race] target
        INNER JOIN #Stage_Race src 
            ON  target.Year     = src.Year 
            AND target.MonthDay = src.MonthDay 
            AND target.JyoCD    = src.JyoCD 
            AND target.Kaiji    = src.Kaiji 
            AND target.Nichiji  = src.Nichiji 
            AND target.RaceNum  = src.RaceNum
        WHERE ISNULL(target.RaceDate, '1900-01-01') <> ISNULL(src.RaceDate, '1900-01-01')
           OR ISNULL(target.YoubiCD, '') <> ISNULL(src.YoubiCD, '')
           OR ISNULL(target.HassoTime, '00:00:00') <> ISNULL(src.HassoTime, '00:00:00')
           OR ISNULL(target.TokuNum, '') <> ISNULL(src.TokuNum, '')
           OR ISNULL(target.Hondai, N'') <> ISNULL(src.Hondai, N'')
           OR ISNULL(target.Fukudai, N'') <> ISNULL(src.Fukudai, N'')
           OR ISNULL(target.Kakko, N'') <> ISNULL(src.Kakko, N'')
           OR ISNULL(target.HondaiEng, '') <> ISNULL(src.HondaiEng, '')
           OR ISNULL(target.FukudaiEng, '') <> ISNULL(src.FukudaiEng, '')
           OR ISNULL(target.KakkoEng, '') <> ISNULL(src.KakkoEng, '')
           OR ISNULL(target.Ryakusyo10, N'') <> ISNULL(src.Ryakusyo10, N'')
           OR ISNULL(target.Ryakusyo6, N'') <> ISNULL(src.Ryakusyo6, N'')
           OR ISNULL(target.Ryakusyo3, N'') <> ISNULL(src.Ryakusyo3, N'')
           OR ISNULL(target.Kubun, '') <> ISNULL(src.Kubun, '')
           OR ISNULL(target.Nkai, '') <> ISNULL(src.Nkai, '')
           OR ISNULL(target.GradeCD, '') <> ISNULL(src.GradeCD, '')
           OR ISNULL(target.SyubetuCD, '') <> ISNULL(src.SyubetuCD, '')
           OR ISNULL(target.KigoCD, '') <> ISNULL(src.KigoCD, '')
           OR ISNULL(target.JyuryoCD, '') <> ISNULL(src.JyuryoCD, '')
           OR ISNULL(target.JyokenCD1, '') <> ISNULL(src.JyokenCD1, '')
           OR ISNULL(target.JyokenCD2, '') <> ISNULL(src.JyokenCD2, '')
           OR ISNULL(target.JyokenCD3, '') <> ISNULL(src.JyokenCD3, '')
           OR ISNULL(target.JyokenCD4, '') <> ISNULL(src.JyokenCD4, '')
           OR ISNULL(target.JyokenCD5, '') <> ISNULL(src.JyokenCD5, '')
           OR ISNULL(target.Kyori, -1) <> ISNULL(src.Kyori, -1)
           OR ISNULL(target.TrackCD, '') <> ISNULL(src.TrackCD, '')
           OR ISNULL(target.CourseKubunCD, '') <> ISNULL(src.CourseKubunCD, '')
           OR ISNULL(target.Honsyokin1, -1) <> ISNULL(src.Honsyokin1, -1)
           OR ISNULL(target.Honsyokin2, -1) <> ISNULL(src.Honsyokin2, -1)
           OR ISNULL(target.Honsyokin3, -1) <> ISNULL(src.Honsyokin3, -1)
           OR ISNULL(target.Honsyokin4, -1) <> ISNULL(src.Honsyokin4, -1)
           OR ISNULL(target.Honsyokin5, -1) <> ISNULL(src.Honsyokin5, -1)
           OR ISNULL(target.Fukasyokin1, -1) <> ISNULL(src.Fukasyokin1, -1)
           OR ISNULL(target.Fukasyokin2, -1) <> ISNULL(src.Fukasyokin2, -1)
           OR ISNULL(target.Fukasyokin3, -1) <> ISNULL(src.Fukasyokin3, -1)
           OR ISNULL(target.Fukasyokin4, -1) <> ISNULL(src.Fukasyokin4, -1)
           OR ISNULL(target.Fukasyokin5, -1) <> ISNULL(src.Fukasyokin5, -1)
           OR ISNULL(target.HaronTimeS3, -1.0) <> ISNULL(src.HaronTimeS3, -1.0)
           OR ISNULL(target.HaronTimeL3, -1.0) <> ISNULL(src.HaronTimeL3, -1.0)
           OR ISNULL(target.Pace_Delta, -999.0) <> ISNULL(src.Pace_Delta, -999.0)
           OR ISNULL(target.Corner1, 255) <> ISNULL(src.Corner1, 255)
           OR ISNULL(target.Corner2, 255) <> ISNULL(src.Corner2, 255)
           OR ISNULL(target.Corner3, 255) <> ISNULL(src.Corner3, 255)
           OR ISNULL(target.Corner4, 255) <> ISNULL(src.Corner4, 255)
           OR ISNULL(target.Syukaisu1, 255) <> ISNULL(src.Syukaisu1, 255)
           OR ISNULL(target.Syukaisu2, 255) <> ISNULL(src.Syukaisu2, 255)
           OR ISNULL(target.Syukaisu3, 255) <> ISNULL(src.Syukaisu3, 255)
           OR ISNULL(target.Syukaisu4, 255) <> ISNULL(src.Syukaisu4, 255)
           OR target.TotalCorners <> src.TotalCorners
           OR ISNULL(target.TenkoCD, '') <> ISNULL(src.TenkoCD, '')
           OR ISNULL(target.SibaBabaCD, '') <> ISNULL(src.SibaBabaCD, '')
           OR ISNULL(target.DirtBabaCD, '') <> ISNULL(src.DirtBabaCD, '')
           OR ISNULL(target.TorokuTosu, 255) <> ISNULL(src.TorokuTosu, 255)
           OR ISNULL(target.SyussoTosu, 255) <> ISNULL(src.SyussoTosu, 255)
           OR ISNULL(target.NyusenTosu, 255) <> ISNULL(src.NyusenTosu, 255);

        SET @RowsUpdated = @@ROWCOUNT;
    END;

    INSERT INTO [dbo].[Dim_Race] WITH (TABLOCK) (
        Year, MonthDay, JyoCD, Kaiji, Nichiji, RaceNum,
        RaceDate, YoubiCD, HassoTime, TokuNum,
        Hondai, Fukudai, Kakko, HondaiEng, FukudaiEng, KakkoEng,
        Ryakusyo10, Ryakusyo6, Ryakusyo3, Kubun, Nkai,
        GradeCD, SyubetuCD, KigoCD, JyuryoCD,
        JyokenCD1, JyokenCD2, JyokenCD3, JyokenCD4, JyokenCD5,
        Kyori, TrackCD, CourseKubunCD,
        Honsyokin1, Honsyokin2, Honsyokin3, Honsyokin4, Honsyokin5,
        Fukasyokin1, Fukasyokin2, Fukasyokin3, Fukasyokin4, Fukasyokin5,
        HaronTimeS3, HaronTimeL3, Pace_Delta,
        Corner1, Corner2, Corner3, Corner4,
        Syukaisu1, Syukaisu2, Syukaisu3, Syukaisu4, TotalCorners,
        TenkoCD, SibaBabaCD, DirtBabaCD, TorokuTosu, SyussoTosu, NyusenTosu
    )
    SELECT 
        src.Year, src.MonthDay, src.JyoCD, src.Kaiji, src.Nichiji, src.RaceNum,
        src.RaceDate, src.YoubiCD, src.HassoTime, src.TokuNum,
        src.Hondai, src.Fukudai, src.Kakko, src.HondaiEng, src.FukudaiEng, src.KakkoEng,
        src.Ryakusyo10, src.Ryakusyo6, src.Ryakusyo3, src.Kubun, src.Nkai,
        src.GradeCD, src.SyubetuCD, src.KigoCD, src.JyuryoCD,
        src.JyokenCD1, src.JyokenCD2, src.JyokenCD3, src.JyokenCD4, src.JyokenCD5,
        src.Kyori, src.TrackCD, src.CourseKubunCD,
        src.Honsyokin1, src.Honsyokin2, src.Honsyokin3, src.Honsyokin4, src.Honsyokin5,
        src.Fukasyokin1, src.Fukasyokin2, src.Fukasyokin3, src.Fukasyokin4, src.Fukasyokin5,
        src.HaronTimeS3, src.HaronTimeL3, src.Pace_Delta,
        src.Corner1, src.Corner2, src.Corner3, src.Corner4,
        src.Syukaisu1, src.Syukaisu2, src.Syukaisu3, src.Syukaisu4, src.TotalCorners,
        src.TenkoCD, src.SibaBabaCD, src.DirtBabaCD, src.TorokuTosu, src.SyussoTosu, src.NyusenTosu
    FROM #Stage_Race src
    WHERE NOT EXISTS (
        SELECT 1 FROM [dbo].[Dim_Race] r 
        WHERE r.Year     = src.Year 
          AND r.MonthDay = src.MonthDay 
          AND r.JyoCD    = src.JyoCD 
          AND r.Kaiji    = src.Kaiji 
          AND r.Nichiji  = src.Nichiji 
          AND r.RaceNum  = src.RaceNum
    )
    ORDER BY src.Year, src.MonthDay, src.JyoCD, src.Kaiji, src.Nichiji, src.RaceNum;

    SET @RowsInserted = @@ROWCOUNT;
    PRINT CONCAT('[Dim_Race] Load Complete -> Updated: ', @RowsUpdated, ', Inserted: ', @RowsInserted);

    DROP TABLE #Stage_Race;

    -- =================================================================
    -- PHASE B: ENSURE ALL 3 DOWNSTREAM ANALYTICS INDEXES EXIST
    -- =================================================================
    IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Dim_Race]') AND name = 'IX_Dim_Race_Date_Track')
        CREATE NONCLUSTERED INDEX IX_Dim_Race_Date_Track 
        ON [dbo].[Dim_Race] (RaceDate, JyoCD, TrackCD, Kyori);

    IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Dim_Race]') AND name = 'IX_Dim_Race_Conditions')
        CREATE NONCLUSTERED INDEX IX_Dim_Race_Conditions 
        ON [dbo].[Dim_Race] (GradeCD, JyuryoCD, SyubetuCD, JyokenCD1);

    IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Dim_Race]') AND name = 'IX_Dim_Race_Weather_Track')
        CREATE NONCLUSTERED INDEX IX_Dim_Race_Weather_Track 
        ON [dbo].[Dim_Race] (TenkoCD, SibaBabaCD, DirtBabaCD);

    IF @FullRebuild = 0
        UPDATE STATISTICS [dbo].[Dim_Race];
END;
GO