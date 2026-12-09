USE [EDBWarehouse];
GO

CREATE OR ALTER PROCEDURE [dbo].[usp_RunFullWarehouseETL]
    @FullRebuild BIT = 0
AS
BEGIN
    SET NOCOUNT ON;
    SET XACT_ABORT ON;

    PRINT CONCAT('=== Starting EDBWarehouse ETL (FullRebuild = ', @FullRebuild, ') ===');

    -- =================================================================
    -- PHASE 0: FULL REBUILD CLEANUP (Drop all FKs & TRUNCATE tables)
    -- =================================================================
    IF @FullRebuild = 1
    BEGIN
        PRINT '[ETL] Full Rebuild: Dropping all Foreign Keys referencing warehouse tables...';

        DECLARE @DropFKSQL NVARCHAR(MAX) = N'';

        SELECT @DropFKSQL +=
            N'ALTER TABLE ' + QUOTENAME(OBJECT_SCHEMA_NAME(fk.parent_object_id)) + N'.' + QUOTENAME(OBJECT_NAME(fk.parent_object_id))
            + N' DROP CONSTRAINT ' + QUOTENAME(fk.name) + N';' + CHAR(13) + CHAR(10)
        FROM sys.foreign_keys fk
        WHERE OBJECT_NAME(fk.referenced_object_id) IN (
            'Fact_Results', 'Dim_Race', 'Dim_Horse', 'Dim_Jockey', 'Dim_Trainer'
        )
           OR OBJECT_NAME(fk.parent_object_id) = 'Fact_Results';

        IF LEN(@DropFKSQL) > 0
            EXEC sp_executesql @DropFKSQL;

        PRINT '[ETL] Full Rebuild: Truncating Fact and Dimension tables...';

        IF OBJECT_ID('[dbo].[Fact_Results]', 'U') IS NOT NULL TRUNCATE TABLE [dbo].[Fact_Results];
        IF OBJECT_ID('[dbo].[Dim_Race]', 'U')     IS NOT NULL TRUNCATE TABLE [dbo].[Dim_Race];
        IF OBJECT_ID('[dbo].[Dim_Horse]', 'U')    IS NOT NULL TRUNCATE TABLE [dbo].[Dim_Horse];
        IF OBJECT_ID('[dbo].[Dim_Jockey]', 'U')   IS NOT NULL TRUNCATE TABLE [dbo].[Dim_Jockey];
        IF OBJECT_ID('[dbo].[Dim_Trainer]', 'U')  IS NOT NULL TRUNCATE TABLE [dbo].[Dim_Trainer];
    END;

    -- =================================================================
    -- PHASE 1: LOAD DIMENSIONS
    -- =================================================================
    EXEC [dbo].[usp_Load_Dim_Horse]   @FullRebuild = @FullRebuild;
    EXEC [dbo].[usp_Load_Dim_Jockey]  @FullRebuild = @FullRebuild;
    EXEC [dbo].[usp_Load_Dim_Trainer] @FullRebuild = @FullRebuild;
    EXEC [dbo].[usp_Load_Dim_Race]    @FullRebuild = @FullRebuild;

    -- =================================================================
    -- PHASE 2: LOAD FACT TABLE
    -- =================================================================
    EXEC [dbo].[usp_Load_Fact_Results] @FullRebuild = @FullRebuild;

    -- =================================================================
    -- PHASE 3: RESTORE & VALIDATE FOREIGN KEYS
    -- =================================================================
    IF @FullRebuild = 1
    BEGIN
        PRINT '[ETL] Full Rebuild: Restoring and validating Foreign Keys...';

        ALTER TABLE [dbo].[Fact_Results] WITH CHECK ADD
            CONSTRAINT FK_Fact_Results_Race    FOREIGN KEY (Race_SK)    REFERENCES [dbo].[Dim_Race](Race_SK),
            CONSTRAINT FK_Fact_Results_Horse   FOREIGN KEY (Horse_SK)   REFERENCES [dbo].[Dim_Horse](Horse_SK),
            CONSTRAINT FK_Fact_Results_Jockey  FOREIGN KEY (Jockey_SK)  REFERENCES [dbo].[Dim_Jockey](Jockey_SK),
            CONSTRAINT FK_Fact_Results_Trainer FOREIGN KEY (Trainer_SK) REFERENCES [dbo].[Dim_Trainer](Trainer_SK);
    END;

    PRINT '=== EDBWarehouse ETL Completed Successfully ===';
END;
GO