USE [EDBWarehouse];
GO

CREATE OR ALTER PROCEDURE [dbo].[usp_Load_Dim_Horse]
    @FullRebuild BIT = 0
AS
BEGIN
    SET NOCOUNT ON;
    SET XACT_ABORT ON;

    DECLARE @RowsUpdated INT = 0;
    DECLARE @RowsInserted INT = 0;

    -- Auto-trigger full rebuild mode if the table has no real horse rows yet
    IF @FullRebuild = 0 AND NOT EXISTS (SELECT 1 FROM [dbo].[Dim_Horse] WHERE Horse_SK > 0)
        SET @FullRebuild = 1;

    -- =================================================================
    -- PHASE A: PRE-LOAD INDEX & TABLE PREPARATION
    -- =================================================================
    IF @FullRebuild = 1
    BEGIN
        PRINT '[Dim_Horse] Mode: FULL REBUILD (dropping downstream indexes & truncating table)...';

        -- Drop the 6 deferred analytics indexes so Pass 1-3 write with minimal B-tree overhead
        IF EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Dim_Horse]') AND name = 'IX_Dim_Horse_Sire_SK')
            DROP INDEX IX_Dim_Horse_Sire_SK ON [dbo].[Dim_Horse];
        IF EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Dim_Horse]') AND name = 'IX_Dim_Horse_Dam_SK')
            DROP INDEX IX_Dim_Horse_Dam_SK ON [dbo].[Dim_Horse];
        IF EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Dim_Horse]') AND name = 'IX_Dim_Horse_BroodmareSire_SK')
            DROP INDEX IX_Dim_Horse_BroodmareSire_SK ON [dbo].[Dim_Horse];
        IF EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Dim_Horse]') AND name = 'IX_Dim_Horse_BreederCode')
            DROP INDEX IX_Dim_Horse_BreederCode ON [dbo].[Dim_Horse];
        IF EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Dim_Horse]') AND name = 'IX_Dim_Horse_BanusiCode')
            DROP INDEX IX_Dim_Horse_BanusiCode ON [dbo].[Dim_Horse];
        IF EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Dim_Horse]') AND name = 'IX_Dim_Horse_SanchiName')
            DROP INDEX IX_Dim_Horse_SanchiName ON [dbo].[Dim_Horse];

        TRUNCATE TABLE [dbo].[Dim_Horse];
    END
    ELSE
    BEGIN
        PRINT '[Dim_Horse] Mode: INCREMENTAL WEEKLY UPDATE';
    END;

    -- Ensure the 5 pipeline-critical nonclustered indexes exist before ETL passes
    IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Dim_Horse]') AND name = 'UQ_Dim_Horse_KettoNum')
        CREATE UNIQUE NONCLUSTERED INDEX UQ_Dim_Horse_KettoNum ON [dbo].[Dim_Horse] (KettoNum) WHERE KettoNum IS NOT NULL;

    IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Dim_Horse]') AND name = 'UQ_Dim_Horse_HansyokuNum')
        CREATE UNIQUE NONCLUSTERED INDEX UQ_Dim_Horse_HansyokuNum ON [dbo].[Dim_Horse] (HansyokuNum) WHERE HansyokuNum IS NOT NULL;

    IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Dim_Horse]') AND name = 'IX_Dim_Horse_Sire_HansyokuNum')
        CREATE NONCLUSTERED INDEX IX_Dim_Horse_Sire_HansyokuNum ON [dbo].[Dim_Horse] (Sire_HansyokuNum);

    IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Dim_Horse]') AND name = 'IX_Dim_Horse_Dam_HansyokuNum')
        CREATE NONCLUSTERED INDEX IX_Dim_Horse_Dam_HansyokuNum ON [dbo].[Dim_Horse] (Dam_HansyokuNum);

    IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Dim_Horse]') AND name = 'IX_Dim_Horse_BMS_HansyokuNum')
        CREATE NONCLUSTERED INDEX IX_Dim_Horse_BMS_HansyokuNum ON [dbo].[Dim_Horse] (BroodmareSire_HansyokuNum);

    -- =================================================================
    -- STEP 0: GUARANTEE SENTINEL ROW (Horse_SK = 0)
    -- =================================================================
    IF NOT EXISTS (SELECT 1 FROM [dbo].[Dim_Horse] WHERE Horse_SK = 0)
    BEGIN
        SET IDENTITY_INSERT [dbo].[Dim_Horse] ON;
        INSERT INTO [dbo].[Dim_Horse] (Horse_SK, Bamei, SexCD, DelKubun)
        VALUES (0, N'Unknown / Unrecorded', '0', 1);
        SET IDENTITY_INSERT [dbo].[Dim_Horse] OFF;
    END;

    -- =================================================================
    -- STEP 1: PRE-STAGE 2010+ RUNNERS FROM N_UMA_RACE
    -- =================================================================
    IF OBJECT_ID('tempdb..#Active2010Runners') IS NOT NULL DROP TABLE #Active2010Runners;

    SELECT DISTINCT 
        LTRIM(RTRIM(KettoNum)) AS KettoNum
    INTO #Active2010Runners
    FROM [everydb].[dbo].[N_UMA_RACE]
    WHERE Year >= '2010'
      AND TRY_CAST(KettoNum AS BIGINT) > 0;

    CREATE UNIQUE CLUSTERED INDEX CIX_Active2010Runners ON #Active2010Runners (KettoNum);

    -- =================================================================
    -- STEP 2: SINGLE-SCAN STAGING TABLE (#Stage_UMA)
    -- =================================================================
    IF OBJECT_ID('tempdb..#Stage_UMA') IS NOT NULL DROP TABLE #Stage_UMA;

    SELECT 
        LTRIM(RTRIM(u.KettoNum)) AS KettoNum,
        LTRIM(RTRIM(u.Bamei)) AS Bamei,
        NULLIF(LTRIM(RTRIM(u.BameiKana)), '') AS BameiKana,
        u.SexCD,
        TRY_CAST(LEFT(LTRIM(u.BirthDate), 4) AS SMALLINT) AS BirthYear,
        u.HinsyuCD,
        u.KeiroCD,

        -- Provenance & Connections
        NULLIF(NULLIF(LTRIM(RTRIM(u.BreederCode)), ''), '00000000') AS BreederCode,
        NULLIF(NULLIF(LTRIM(RTRIM(u.BanusiCode)), ''), '000000') AS BanusiCode,
        NULLIF(LTRIM(RTRIM(u.SanchiName)), '') AS SanchiName,

        -- Parent Natural Keys (Cleaned)
        NULLIF(NULLIF(LTRIM(RTRIM(u.Ketto3InfoHansyokuNum1)), ''), '0000000000') AS Sire_HansyokuNum,
        NULLIF(NULLIF(LTRIM(RTRIM(u.Ketto3InfoHansyokuNum2)), ''), '0000000000') AS Dam_HansyokuNum,
        NULLIF(NULLIF(LTRIM(RTRIM(u.Ketto3InfoHansyokuNum5)), ''), '0000000000') AS BroodmareSire_HansyokuNum,

        -- Parent Names (Preserved for in-memory stub generation)
        NULLIF(LTRIM(RTRIM(u.Ketto3InfoBamei1)), '') AS Sire_Bamei,
        NULLIF(LTRIM(RTRIM(u.Ketto3InfoBamei2)), '') AS Dam_Bamei,
        NULLIF(LTRIM(RTRIM(u.Ketto3InfoBamei5)), '') AS BroodmareSire_Bamei,

        TRY_CAST(u.DelKubun AS TINYINT) AS DelKubun,
        TRY_CONVERT(DATE, NULLIF(u.RegDate, '00000000'), 112) AS RegDate,
        TRY_CONVERT(DATE, NULLIF(u.DelDate, '00000000'), 112) AS DelDate
    INTO #Stage_UMA
    FROM [everydb].[dbo].[N_UMA] u
    WHERE u.KettoNum IS NOT NULL 
      AND TRY_CAST(u.KettoNum AS BIGINT) > 0
      AND (
          TRY_CAST(LEFT(LTRIM(u.BirthDate), 4) AS SMALLINT) >= 2010
          OR EXISTS (
              SELECT 1 FROM #Active2010Runners ar 
              WHERE ar.KettoNum = LTRIM(RTRIM(u.KettoNum))
          )
      );

    CREATE UNIQUE CLUSTERED INDEX CIX_Stage_UMA ON #Stage_UMA (KettoNum);
    DROP TABLE #Active2010Runners;

    -- =================================================================
    -- ETL PASS 1: CHANGE-DETECTED UPDATE & INSERT INTO DIM_HORSE
    -- =================================================================
    IF @FullRebuild = 0
    BEGIN
        UPDATE target
        SET 
            target.Bamei = src.Bamei,
            target.BameiKana = src.BameiKana,
            target.SexCD = src.SexCD,
            target.BirthYear = src.BirthYear,
            target.HinsyuCD = src.HinsyuCD,
            target.KeiroCD = src.KeiroCD,
            target.BreederCode = src.BreederCode,
            target.BanusiCode = src.BanusiCode,
            target.SanchiName = src.SanchiName,
            target.Sire_HansyokuNum = src.Sire_HansyokuNum,
            target.Dam_HansyokuNum = src.Dam_HansyokuNum,
            target.BroodmareSire_HansyokuNum = src.BroodmareSire_HansyokuNum,
            target.DelKubun = src.DelKubun,
            target.RegDate = src.RegDate,
            target.DelDate = src.DelDate,
            target.Updated_Timestamp = GETDATE()
        FROM [dbo].[Dim_Horse] target
        INNER JOIN #Stage_UMA src 
            ON target.KettoNum = src.KettoNum
        WHERE ISNULL(target.Bamei, N'') <> ISNULL(src.Bamei, N'')
           OR ISNULL(target.BameiKana, N'') <> ISNULL(src.BameiKana, N'')
           OR ISNULL(target.SexCD, '') <> ISNULL(src.SexCD, '')
           OR ISNULL(target.BirthYear, -1) <> ISNULL(src.BirthYear, -1)
           OR ISNULL(target.HinsyuCD, '') <> ISNULL(src.HinsyuCD, '')
           OR ISNULL(target.KeiroCD, '') <> ISNULL(src.KeiroCD, '')
           OR ISNULL(target.BreederCode, '') <> ISNULL(src.BreederCode, '')
           OR ISNULL(target.BanusiCode, '') <> ISNULL(src.BanusiCode, '')
           OR ISNULL(target.SanchiName, N'') <> ISNULL(src.SanchiName, N'')
           OR ISNULL(target.Sire_HansyokuNum, '') <> ISNULL(src.Sire_HansyokuNum, '')
           OR ISNULL(target.Dam_HansyokuNum, '') <> ISNULL(src.Dam_HansyokuNum, '')
           OR ISNULL(target.BroodmareSire_HansyokuNum, '') <> ISNULL(src.BroodmareSire_HansyokuNum, '')
           OR ISNULL(target.DelKubun, 255) <> ISNULL(src.DelKubun, 255)
           OR ISNULL(target.RegDate, '1900-01-01') <> ISNULL(src.RegDate, '1900-01-01')
           OR ISNULL(target.DelDate, '1900-01-01') <> ISNULL(src.DelDate, '1900-01-01');

        SET @RowsUpdated = @@ROWCOUNT;
    END;

    INSERT INTO [dbo].[Dim_Horse] WITH (TABLOCK) (
        KettoNum, Bamei, BameiKana, SexCD, BirthYear, 
        HinsyuCD, KeiroCD, BreederCode, BanusiCode, SanchiName,
        Sire_HansyokuNum, Dam_HansyokuNum, BroodmareSire_HansyokuNum,
        DelKubun, RegDate, DelDate
    )
    SELECT 
        src.KettoNum, src.Bamei, src.BameiKana, src.SexCD, src.BirthYear, 
        src.HinsyuCD, src.KeiroCD, src.BreederCode, src.BanusiCode, src.SanchiName,
        src.Sire_HansyokuNum, src.Dam_HansyokuNum, src.BroodmareSire_HansyokuNum,
        src.DelKubun, src.RegDate, src.DelDate
    FROM #Stage_UMA src
    WHERE NOT EXISTS (
        SELECT 1 FROM [dbo].[Dim_Horse] h 
        WHERE h.KettoNum = src.KettoNum
    );

    SET @RowsInserted = @@ROWCOUNT;
    PRINT CONCAT('[Dim_Horse] Pass 1 (N_UMA) -> Updated: ', @RowsUpdated, ', Inserted: ', @RowsInserted);

    -- =================================================================
    -- ETL PRE-STAGING: EXTRACT ACTIVE PEDIGREE KEYS
    -- =================================================================
    IF OBJECT_ID('tempdb..#ActivePedigree') IS NOT NULL DROP TABLE #ActivePedigree;

    SELECT DISTINCT p.HansyokuNum
    INTO #ActivePedigree
    FROM #Stage_UMA u
    CROSS APPLY (VALUES 
        (u.Sire_HansyokuNum), 
        (u.Dam_HansyokuNum), 
        (u.BroodmareSire_HansyokuNum)
    ) p(HansyokuNum)
    WHERE p.HansyokuNum IS NOT NULL;

    CREATE UNIQUE CLUSTERED INDEX CIX_ActivePedigree ON #ActivePedigree (HansyokuNum);

    -- =================================================================
    -- ETL PASS 2: SCOPED BREEDING RECONCILIATION FROM N_HANSYOKU
    -- =================================================================
    IF OBJECT_ID('tempdb..#FilteredHans') IS NOT NULL DROP TABLE #FilteredHans;

    SELECT 
        raw.HansyokuNum,
        raw.KettoNum,
        raw.Bamei,
        raw.SexCD,
        raw.BirthYear,
        raw.SanchiName
    INTO #FilteredHans
    FROM (
        SELECT 
            LTRIM(RTRIM(h.HansyokuNum)) AS HansyokuNum,
            CASE 
                WHEN TRY_CAST(h.KettoNum AS BIGINT) > 0 
                THEN LTRIM(RTRIM(h.KettoNum)) 
                ELSE NULL 
            END AS KettoNum,
            LTRIM(RTRIM(h.Bamei)) AS Bamei,
            h.SexCD,
            TRY_CAST(h.BirthYear AS SMALLINT) AS BirthYear,
            NULLIF(LTRIM(RTRIM(h.SanchiName)), '') AS SanchiName,
            ROW_NUMBER() OVER (
                PARTITION BY h.HansyokuNum 
                ORDER BY 
                    CASE WHEN TRY_CAST(h.KettoNum AS BIGINT) > 0 THEN 0 ELSE 1 END ASC,
                    TRY_CONVERT(INT, h.MakeDate) DESC,
                    CASE WHEN TRY_CAST(h.BirthYear AS SMALLINT) > 0 THEN 0 ELSE 1 END ASC,
                    LEN(LTRIM(RTRIM(h.Bamei))) DESC
            ) AS rn
        FROM [everydb].[dbo].[N_HANSYOKU] h
        WHERE TRY_CAST(h.HansyokuNum AS BIGINT) > 0
          AND (
              EXISTS (
                  SELECT 1 FROM #Stage_UMA su 
                  WHERE su.KettoNum = LTRIM(RTRIM(h.KettoNum))
              )
              OR EXISTS (
                  SELECT 1 FROM #ActivePedigree ap 
                  WHERE ap.HansyokuNum = LTRIM(RTRIM(h.HansyokuNum))
              )
          )
    ) raw
    WHERE raw.rn = 1;

    CREATE UNIQUE CLUSTERED INDEX CIX_Temp_HansyokuNum ON #FilteredHans (HansyokuNum);
    CREATE NONCLUSTERED INDEX IX_Temp_KettoNum ON #FilteredHans (KettoNum) WHERE KettoNum IS NOT NULL;

    -- Step 2A: Link HansyokuNum and enrich missing attributes on existing runners
    UPDATE target
    SET 
        target.HansyokuNum = COALESCE(target.HansyokuNum, src.HansyokuNum),
        target.BirthYear   = COALESCE(target.BirthYear, src.BirthYear),
        target.SanchiName  = COALESCE(target.SanchiName, src.SanchiName),
        target.Updated_Timestamp = GETDATE()
    FROM [dbo].[Dim_Horse] target
    INNER JOIN #FilteredHans src 
        ON target.KettoNum = src.KettoNum
    WHERE (target.HansyokuNum IS NULL AND src.HansyokuNum IS NOT NULL)
       OR (target.BirthYear IS NULL AND src.BirthYear IS NOT NULL)
       OR (target.SanchiName IS NULL AND src.SanchiName IS NOT NULL);

    SET @RowsUpdated = @@ROWCOUNT;

    -- Step 2B: Insert pedigree ancestors from N_HANSYOKU
    INSERT INTO [dbo].[Dim_Horse] WITH (TABLOCK) (
        KettoNum, HansyokuNum, Bamei, SexCD, BirthYear, SanchiName, DelKubun
    )
    SELECT 
        src.KettoNum,
        src.HansyokuNum,
        src.Bamei,
        src.SexCD,
        src.BirthYear,
        src.SanchiName,
        1
    FROM #FilteredHans src
    WHERE NOT EXISTS (
        SELECT 1 FROM [dbo].[Dim_Horse] h 
        WHERE h.HansyokuNum = src.HansyokuNum
    )
    AND NOT EXISTS (
        SELECT 1 FROM [dbo].[Dim_Horse] h 
        WHERE h.KettoNum = src.KettoNum 
          AND src.KettoNum IS NOT NULL
    );

    SET @RowsInserted = @@ROWCOUNT;
    PRINT CONCAT('[Dim_Horse] Pass 2 (N_HANSYOKU) -> Enriched: ', @RowsUpdated, ', Inserted: ', @RowsInserted);

    DROP TABLE #FilteredHans;
    DROP TABLE #ActivePedigree;

    -- =================================================================
    -- ETL PASS 2.5: IN-MEMORY ANCESTOR STUB GENERATION
    -- =================================================================
    ;WITH ReferencedAncestors AS (
        SELECT 
            v.HansyokuNum,
            MAX(v.Bamei) AS Bamei,
            MIN(v.SexCD) AS SexCD
        FROM #Stage_UMA u
        CROSS APPLY (VALUES 
            (u.Sire_HansyokuNum, u.Sire_Bamei, '1'),
            (u.Dam_HansyokuNum, u.Dam_Bamei, '2'),
            (u.BroodmareSire_HansyokuNum, u.BroodmareSire_Bamei, '1')
        ) v(HansyokuNum, Bamei, SexCD)
        WHERE v.HansyokuNum IS NOT NULL
        GROUP BY v.HansyokuNum
    )
    INSERT INTO [dbo].[Dim_Horse] WITH (TABLOCK) (
        HansyokuNum, Bamei, SexCD, DelKubun
    )
    SELECT 
        src.HansyokuNum,
        ISNULL(src.Bamei, N'Unknown Ancestor (' + src.HansyokuNum + N')'),
        src.SexCD,
        1
    FROM ReferencedAncestors src
    WHERE NOT EXISTS (
        SELECT 1 FROM [dbo].[Dim_Horse] h 
        WHERE h.HansyokuNum = src.HansyokuNum
    );

    SET @RowsInserted = @@ROWCOUNT;
    PRINT CONCAT('[Dim_Horse] Pass 2.5 (Ancestor Stubs) -> Inserted: ', @RowsInserted);

    DROP TABLE #Stage_UMA;

    -- =================================================================
    -- ETL PASS 3: SELF-REFERENTIAL SURROGATE KEY RESOLUTION
    -- =================================================================
    UPDATE h
    SET 
        h.Sire_Horse_SK          = ISNULL(s.Horse_SK, 0),
        h.Dam_Horse_SK           = ISNULL(d.Horse_SK, 0),
        h.BroodmareSire_Horse_SK = ISNULL(bms.Horse_SK, 0),
        h.Updated_Timestamp      = GETDATE()
    FROM [dbo].[Dim_Horse] h
    LEFT JOIN [dbo].[Dim_Horse] s   
        ON h.Sire_HansyokuNum = s.HansyokuNum 
       AND h.Sire_HansyokuNum IS NOT NULL
       AND s.HansyokuNum IS NOT NULL
    LEFT JOIN [dbo].[Dim_Horse] d   
        ON h.Dam_HansyokuNum = d.HansyokuNum 
       AND h.Dam_HansyokuNum IS NOT NULL
       AND d.HansyokuNum IS NOT NULL
    LEFT JOIN [dbo].[Dim_Horse] bms 
        ON h.BroodmareSire_HansyokuNum = bms.HansyokuNum 
       AND h.BroodmareSire_HansyokuNum IS NOT NULL
       AND bms.HansyokuNum IS NOT NULL
    WHERE h.Horse_SK <> 0
      AND (
          ISNULL(h.Sire_Horse_SK, -1) <> ISNULL(s.Horse_SK, 0)
          OR ISNULL(h.Dam_Horse_SK, -1) <> ISNULL(d.Horse_SK, 0)
          OR ISNULL(h.BroodmareSire_Horse_SK, -1) <> ISNULL(bms.Horse_SK, 0)
      );

    SET @RowsUpdated = @@ROWCOUNT;
    PRINT CONCAT('[Dim_Horse] Pass 3 (Pedigree SK Resolution) -> Updated: ', @RowsUpdated);

    -- =================================================================
    -- PHASE B: ENSURE ALL 6 DOWNSTREAM ANALYTICS INDEXES EXIST
    -- Built in parallel after full rebuilds, or verified on weekly runs.
    -- =================================================================
    IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Dim_Horse]') AND name = 'IX_Dim_Horse_Sire_SK')
        CREATE NONCLUSTERED INDEX IX_Dim_Horse_Sire_SK ON [dbo].[Dim_Horse] (Sire_Horse_SK);

    IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Dim_Horse]') AND name = 'IX_Dim_Horse_Dam_SK')
        CREATE NONCLUSTERED INDEX IX_Dim_Horse_Dam_SK ON [dbo].[Dim_Horse] (Dam_Horse_SK);

    IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Dim_Horse]') AND name = 'IX_Dim_Horse_BroodmareSire_SK')
        CREATE NONCLUSTERED INDEX IX_Dim_Horse_BroodmareSire_SK ON [dbo].[Dim_Horse] (BroodmareSire_Horse_SK);

    IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Dim_Horse]') AND name = 'IX_Dim_Horse_BreederCode')
        CREATE NONCLUSTERED INDEX IX_Dim_Horse_BreederCode ON [dbo].[Dim_Horse] (BreederCode) WHERE BreederCode IS NOT NULL;

    IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Dim_Horse]') AND name = 'IX_Dim_Horse_BanusiCode')
        CREATE NONCLUSTERED INDEX IX_Dim_Horse_BanusiCode ON [dbo].[Dim_Horse] (BanusiCode) WHERE BanusiCode IS NOT NULL;

    IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('[dbo].[Dim_Horse]') AND name = 'IX_Dim_Horse_SanchiName')
        CREATE NONCLUSTERED INDEX IX_Dim_Horse_SanchiName ON [dbo].[Dim_Horse] (SanchiName) WHERE SanchiName IS NOT NULL;

    IF @FullRebuild = 0
        UPDATE STATISTICS [dbo].[Dim_Horse];
END;
GO