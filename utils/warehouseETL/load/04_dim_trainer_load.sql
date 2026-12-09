USE [EDBWarehouse];
GO

CREATE OR ALTER PROCEDURE [dbo].[usp_Load_Dim_Trainer]
    @FullRebuild BIT = 0
AS
BEGIN
    SET NOCOUNT ON;
    SET XACT_ABORT ON;

    DECLARE @RowsUpdated INT = 0;
    DECLARE @RowsInserted INT = 0;

    -- Auto-trigger full rebuild mode if the table has no real trainer rows yet
    IF @FullRebuild = 0 AND NOT EXISTS (SELECT 1 FROM [dbo].[Dim_Trainer] WHERE Trainer_SK > 0)
        SET @FullRebuild = 1;

    -- =================================================================
    -- PHASE A: PRE-LOAD INDEX & TABLE PREPARATION
    -- =================================================================
    IF @FullRebuild = 1
    BEGIN
        PRINT '[Dim_Trainer] Mode: FULL REBUILD (dropping downstream indexes & truncating table)...';

        IF EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Dim_Trainer]') AND name = 'IX_Dim_Trainer_Affiliation')
            DROP INDEX IX_Dim_Trainer_Affiliation ON [dbo].[Dim_Trainer];

        TRUNCATE TABLE [dbo].[Dim_Trainer];
    END
    ELSE
    BEGIN
        PRINT '[Dim_Trainer] Mode: INCREMENTAL WEEKLY UPDATE';
    END;

    -- Ensure the pipeline-critical unique natural key index exists before Step 2
    IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Dim_Trainer]') AND name = 'UQ_Dim_Trainer_ChokyosiCode')
        CREATE UNIQUE NONCLUSTERED INDEX UQ_Dim_Trainer_ChokyosiCode 
        ON [dbo].[Dim_Trainer] (ChokyosiCode);

    -- =================================================================
    -- STEP 0: SEED SENTINEL ENTITY (Trainer_SK = 0)
    -- =================================================================
    IF NOT EXISTS (SELECT 1 FROM [dbo].[Dim_Trainer] WHERE Trainer_SK = 0)
    BEGIN
        SET IDENTITY_INSERT [dbo].[Dim_Trainer] ON;
        INSERT INTO [dbo].[Dim_Trainer] (
            Trainer_SK, ChokyosiCode, ChokyosiName, ChokyosiNameKana, ChokyosiRyakusyo, ChokyosiNameEng,
            SexCD, TozaiCD, Syotai, BirthDate, IssueDate, DelDate, DelKubun
        )
        VALUES (
            0, '00000', N'不明', N'ﾌﾒｲ', N'不明', 'Unknown',
            '0', '0', NULL, NULL, NULL, NULL, 1
        );
        SET IDENTITY_INSERT [dbo].[Dim_Trainer] OFF;
    END;

    -- =================================================================
    -- STEP 1: SINGLE-SCAN STAGING & DATA SANITIZATION (#Stage_Trainer)
    -- =================================================================
    IF OBJECT_ID('tempdb..#Stage_Trainer') IS NOT NULL DROP TABLE #Stage_Trainer;

    SELECT 
        CAST(c.ChokyosiCode AS CHAR(5)) AS ChokyosiCode,
        CAST(LTRIM(RTRIM(c.ChokyosiName)) AS NVARCHAR(34)) AS ChokyosiName,
        
        -- Collation-safe 5-pass space halving: collapses fixed-width whitespace to 1 space
        NULLIF(
            REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(
                LTRIM(RTRIM(REPLACE(c.ChokyosiNameKana, N' ', ' '))),
            '  ', ' '), '  ', ' '), '  ', ' '), '  ', ' '), '  ', ' '),
            ''
        ) AS ChokyosiNameKana,

        CAST(NULLIF(LTRIM(RTRIM(c.ChokyosiRyakusyo)), '') AS NVARCHAR(10)) AS ChokyosiRyakusyo,
        NULLIF(LTRIM(RTRIM(c.ChokyosiNameEng)), '') AS ChokyosiNameEng,
        NULLIF(c.SexCD, '0') AS SexCD,
        NULLIF(c.TozaiCD, '0') AS TozaiCD,
        CAST(NULLIF(LTRIM(RTRIM(c.Syotai)), '') AS NVARCHAR(10)) AS Syotai,
        
        -- Atomic ISO Style 112 Date Parsing
        TRY_CONVERT(DATE, c.BirthDate, 112) AS BirthDate,
        TRY_CONVERT(DATE, c.IssueDate, 112) AS IssueDate,
        TRY_CONVERT(DATE, c.DelDate, 112) AS DelDate,
        ISNULL(TRY_CAST(c.DelKubun AS TINYINT), 0) AS DelKubun
    INTO #Stage_Trainer
    FROM [everydb].[dbo].[N_CHOKYO] c
    WHERE c.ChokyosiCode > '00000';

    CREATE UNIQUE CLUSTERED INDEX CIX_Stage_Trainer ON #Stage_Trainer (ChokyosiCode);

    -- =================================================================
    -- STEP 2: CHANGE-DETECTED UPDATE & BULK INSERT INTO DIM_TRAINER
    -- =================================================================
    IF @FullRebuild = 0
    BEGIN
        UPDATE target
        SET 
            target.ChokyosiName = src.ChokyosiName,
            target.ChokyosiNameKana = src.ChokyosiNameKana,
            target.ChokyosiRyakusyo = src.ChokyosiRyakusyo,
            target.ChokyosiNameEng = src.ChokyosiNameEng,
            target.SexCD = src.SexCD,
            target.TozaiCD = src.TozaiCD,
            target.Syotai = src.Syotai,
            target.BirthDate = src.BirthDate,
            target.IssueDate = src.IssueDate,
            target.DelDate = src.DelDate,
            target.DelKubun = src.DelKubun,
            target.Updated_Timestamp = GETDATE()
        FROM [dbo].[Dim_Trainer] target
        INNER JOIN #Stage_Trainer src 
            ON target.ChokyosiCode = src.ChokyosiCode
        WHERE target.Trainer_SK <> 0
          AND (
              target.DelKubun <> src.DelKubun
              OR ISNULL(target.TozaiCD, '') <> ISNULL(src.TozaiCD, '')
              OR ISNULL(target.Syotai, N'') <> ISNULL(src.Syotai, N'')
              OR target.ChokyosiName <> src.ChokyosiName
              OR ISNULL(target.ChokyosiNameKana, N'') <> ISNULL(src.ChokyosiNameKana, N'')
              OR ISNULL(target.ChokyosiRyakusyo, N'') <> ISNULL(src.ChokyosiRyakusyo, N'')
              OR ISNULL(target.DelDate, '1900-01-01') <> ISNULL(src.DelDate, '1900-01-01')
          );

        SET @RowsUpdated = @@ROWCOUNT;
    END;

    INSERT INTO [dbo].[Dim_Trainer] WITH (TABLOCK) (
        ChokyosiCode, ChokyosiName, ChokyosiNameKana, ChokyosiRyakusyo, ChokyosiNameEng,
        SexCD, TozaiCD, Syotai,
        BirthDate, IssueDate, DelDate, DelKubun
    )
    SELECT 
        src.ChokyosiCode, src.ChokyosiName, src.ChokyosiNameKana, src.ChokyosiRyakusyo, src.ChokyosiNameEng,
        src.SexCD, src.TozaiCD, src.Syotai,
        src.BirthDate, src.IssueDate, src.DelDate, src.DelKubun
    FROM #Stage_Trainer src
    WHERE NOT EXISTS (
        SELECT 1 FROM [dbo].[Dim_Trainer] t 
        WHERE t.ChokyosiCode = src.ChokyosiCode
    )
    ORDER BY src.ChokyosiCode;

    SET @RowsInserted = @@ROWCOUNT;
    PRINT CONCAT('[Dim_Trainer] Load Complete -> Updated: ', @RowsUpdated, ', Inserted: ', @RowsInserted);

    DROP TABLE #Stage_Trainer;

    -- =================================================================
    -- PHASE B: ENSURE DOWNSTREAM ANALYTICS INDEX EXISTS
    -- =================================================================
    IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Dim_Trainer]') AND name = 'IX_Dim_Trainer_Affiliation')
        CREATE NONCLUSTERED INDEX IX_Dim_Trainer_Affiliation 
        ON [dbo].[Dim_Trainer] (TozaiCD, DelKubun) 
        INCLUDE (ChokyosiName);

    IF @FullRebuild = 0
        UPDATE STATISTICS [dbo].[Dim_Trainer];
END;
GO