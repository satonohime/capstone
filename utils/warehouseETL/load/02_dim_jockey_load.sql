USE [EDBWarehouse];
GO

CREATE OR ALTER PROCEDURE [dbo].[usp_Load_Dim_Jockey]
    @FullRebuild BIT = 0
AS
BEGIN
    SET NOCOUNT ON;
    SET XACT_ABORT ON;

    DECLARE @RowsUpdated INT = 0;
    DECLARE @RowsInserted INT = 0;

    -- Auto-trigger full rebuild mode if the table has no real jockey rows yet
    IF @FullRebuild = 0 AND NOT EXISTS (SELECT 1 FROM [dbo].[Dim_Jockey] WHERE Jockey_SK > 0)
        SET @FullRebuild = 1;

    -- =================================================================
    -- PHASE A: PRE-LOAD INDEX & TABLE PREPARATION
    -- =================================================================
    IF @FullRebuild = 1
    BEGIN
        PRINT '[Dim_Jockey] Mode: FULL REBUILD (dropping downstream indexes & truncating table)...';

        IF EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Dim_Jockey]') AND name = 'IX_Dim_Jockey_Affiliation')
            DROP INDEX IX_Dim_Jockey_Affiliation ON [dbo].[Dim_Jockey];
        IF EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Dim_Jockey]') AND name = 'IX_Dim_Jockey_Trainer')
            DROP INDEX IX_Dim_Jockey_Trainer ON [dbo].[Dim_Jockey];

        TRUNCATE TABLE [dbo].[Dim_Jockey];
    END
    ELSE
    BEGIN
        PRINT '[Dim_Jockey] Mode: INCREMENTAL WEEKLY UPDATE';
    END;

    -- Ensure the pipeline-critical unique natural key index exists before Step 2
    IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Dim_Jockey]') AND name = 'UQ_Dim_Jockey_KisyuCode')
        CREATE UNIQUE NONCLUSTERED INDEX UQ_Dim_Jockey_KisyuCode 
        ON [dbo].[Dim_Jockey] (KisyuCode);

    -- =================================================================
    -- STEP 0: SEED SENTINEL ENTITY (Jockey_SK = 0)
    -- =================================================================
    IF NOT EXISTS (SELECT 1 FROM [dbo].[Dim_Jockey] WHERE Jockey_SK = 0)
    BEGIN
        SET IDENTITY_INSERT [dbo].[Dim_Jockey] ON;
        INSERT INTO [dbo].[Dim_Jockey] (
            Jockey_SK, KisyuCode, KisyuName, KisyuNameKana, KisyuRyakusyo, KisyuNameEng,
            SexCD, TozaiCD, Syotai, SikakuCD, MinaraiCD, ChokyosiCode, ChokyosiRyakusyo,
            BirthDate, IssueDate, DelDate, DelKubun
        )
        VALUES (
            0, '00000', N'不明', N'ﾌﾒｲ', N'不明', 'Unknown',
            '0', '0', NULL, '0', '0', NULL, NULL,
            NULL, NULL, NULL, 1
        );
        SET IDENTITY_INSERT [dbo].[Dim_Jockey] OFF;
    END;

    -- =================================================================
    -- STEP 1: SINGLE-SCAN STAGING & DATA SANITIZATION (#Stage_Jockey)
    -- =================================================================
    IF OBJECT_ID('tempdb..#Stage_Jockey') IS NOT NULL DROP TABLE #Stage_Jockey;

    SELECT 
        CAST(k.KisyuCode AS CHAR(5)) AS KisyuCode,
        CAST(LTRIM(RTRIM(k.KisyuName)) AS NVARCHAR(34)) AS KisyuName,
        
        -- Collation-safe 5-pass space halving: collapses fixed-width whitespace to 1 space
        NULLIF(
            REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(
                LTRIM(RTRIM(REPLACE(k.KisyuNameKana, N' ', ' '))),
            '  ', ' '), '  ', ' '), '  ', ' '), '  ', ' '), '  ', ' '),
            ''
        ) AS KisyuNameKana,

        CAST(NULLIF(LTRIM(RTRIM(k.KisyuRyakusyo)), '') AS NVARCHAR(10)) AS KisyuRyakusyo,
        NULLIF(LTRIM(RTRIM(k.KisyuNameEng)), '') AS KisyuNameEng,
        NULLIF(k.SexCD, '0') AS SexCD,
        NULLIF(k.TozaiCD, '0') AS TozaiCD,
        CAST(NULLIF(LTRIM(RTRIM(k.Syotai)), '') AS NVARCHAR(10)) AS Syotai,
        NULLIF(k.SikakuCD, '0') AS SikakuCD,
        NULLIF(k.MinaraiCD, ' ') AS MinaraiCD,
        NULLIF(CAST(k.ChokyosiCode AS CHAR(5)), '00000') AS ChokyosiCode,
        CAST(NULLIF(LTRIM(RTRIM(k.ChokyosiRyakusyo)), '') AS NVARCHAR(10)) AS ChokyosiRyakusyo,
        
        -- Atomic ISO Style 112 Date Parsing
        TRY_CONVERT(DATE, k.BirthDate, 112) AS BirthDate,
        TRY_CONVERT(DATE, k.IssueDate, 112) AS IssueDate,
        TRY_CONVERT(DATE, k.DelDate, 112) AS DelDate,
        ISNULL(TRY_CAST(k.DelKubun AS TINYINT), 0) AS DelKubun
    INTO #Stage_Jockey
    FROM [everydb].[dbo].[N_KISYU] k
    WHERE k.KisyuCode > '00000';

    CREATE UNIQUE CLUSTERED INDEX CIX_Stage_Jockey ON #Stage_Jockey (KisyuCode);

    -- =================================================================
    -- STEP 2: CHANGE-DETECTED UPDATE & BULK INSERT INTO DIM_JOCKEY
    -- =================================================================
    IF @FullRebuild = 0
    BEGIN
        UPDATE target
        SET 
            target.KisyuName = src.KisyuName,
            target.KisyuNameKana = src.KisyuNameKana,
            target.KisyuRyakusyo = src.KisyuRyakusyo,
            target.KisyuNameEng = src.KisyuNameEng,
            target.SexCD = src.SexCD,
            target.TozaiCD = src.TozaiCD,
            target.Syotai = src.Syotai,
            target.SikakuCD = src.SikakuCD,
            target.MinaraiCD = src.MinaraiCD,
            target.ChokyosiCode = src.ChokyosiCode,
            target.ChokyosiRyakusyo = src.ChokyosiRyakusyo,
            target.BirthDate = src.BirthDate,
            target.IssueDate = src.IssueDate,
            target.DelDate = src.DelDate,
            target.DelKubun = src.DelKubun,
            target.Updated_Timestamp = GETDATE()
        FROM [dbo].[Dim_Jockey] target
        INNER JOIN #Stage_Jockey src 
            ON target.KisyuCode = src.KisyuCode
        WHERE target.Jockey_SK <> 0
          AND (
              target.DelKubun <> src.DelKubun
              OR ISNULL(target.MinaraiCD, '') <> ISNULL(src.MinaraiCD, '')
              OR ISNULL(target.SikakuCD, '') <> ISNULL(src.SikakuCD, '')
              OR ISNULL(target.ChokyosiCode, '') <> ISNULL(src.ChokyosiCode, '')
              OR ISNULL(target.ChokyosiRyakusyo, N'') <> ISNULL(src.ChokyosiRyakusyo, N'')
              OR ISNULL(target.TozaiCD, '') <> ISNULL(src.TozaiCD, '')
              OR ISNULL(target.Syotai, N'') <> ISNULL(src.Syotai, N'')
              OR target.KisyuName <> src.KisyuName
              OR ISNULL(target.KisyuNameKana, N'') <> ISNULL(src.KisyuNameKana, N'')
              OR ISNULL(target.KisyuRyakusyo, N'') <> ISNULL(src.KisyuRyakusyo, N'')
              OR ISNULL(target.DelDate, '1900-01-01') <> ISNULL(src.DelDate, '1900-01-01')
          );

        SET @RowsUpdated = @@ROWCOUNT;
    END;

    INSERT INTO [dbo].[Dim_Jockey] WITH (TABLOCK) (
        KisyuCode, KisyuName, KisyuNameKana, KisyuRyakusyo, KisyuNameEng,
        SexCD, TozaiCD, Syotai, SikakuCD, MinaraiCD,
        ChokyosiCode, ChokyosiRyakusyo,
        BirthDate, IssueDate, DelDate, DelKubun
    )
    SELECT 
        src.KisyuCode, src.KisyuName, src.KisyuNameKana, src.KisyuRyakusyo, src.KisyuNameEng,
        src.SexCD, src.TozaiCD, src.Syotai, src.SikakuCD, src.MinaraiCD,
        src.ChokyosiCode, src.ChokyosiRyakusyo,
        src.BirthDate, src.IssueDate, src.DelDate, src.DelKubun
    FROM #Stage_Jockey src
    WHERE NOT EXISTS (
        SELECT 1 FROM [dbo].[Dim_Jockey] j 
        WHERE j.KisyuCode = src.KisyuCode
    )
    ORDER BY src.KisyuCode;

    SET @RowsInserted = @@ROWCOUNT;
    PRINT CONCAT('[Dim_Jockey] Load Complete -> Updated: ', @RowsUpdated, ', Inserted: ', @RowsInserted);

    DROP TABLE #Stage_Jockey;

    -- =================================================================
    -- PHASE B: ENSURE ALL 2 DOWNSTREAM ANALYTICS INDEXES EXIST
    -- =================================================================
    IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Dim_Jockey]') AND name = 'IX_Dim_Jockey_Affiliation')
        CREATE NONCLUSTERED INDEX IX_Dim_Jockey_Affiliation 
        ON [dbo].[Dim_Jockey] (TozaiCD, DelKubun) 
        INCLUDE (KisyuName, MinaraiCD);

    IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Dim_Jockey]') AND name = 'IX_Dim_Jockey_Trainer')
        CREATE NONCLUSTERED INDEX IX_Dim_Jockey_Trainer 
        ON [dbo].[Dim_Jockey] (ChokyosiCode) 
        WHERE ChokyosiCode IS NOT NULL;

    IF @FullRebuild = 0
        UPDATE STATISTICS [dbo].[Dim_Jockey];
END;
GO