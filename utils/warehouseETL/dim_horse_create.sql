CREATE TABLE Dim_Horse (
    Horse_SK INT IDENTITY(1,1) PRIMARY KEY,
    Bamei VARCHAR(50) NOT NULL,
    KettoNum VARCHAR(10) NOT NULL,
    BirthDate DATE,                          
    SexCode INT,              
    Sire_KettoNum VARCHAR(10),
    Dam_KettoNum VARCHAR(10),
    BreederCode VARCHAR(8),                  --Farm
    SanchiName NVARCHAR(20)                  --Region
);