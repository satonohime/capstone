CREATE TABLE Dim_Horse (
    Horse_SK INT IDENTITY(1,1) PRIMARY KEY,
    KettoNum VARCHAR(10) NOT NULL,           
    HorseName NVARCHAR(100),
    BirthDate DATE,                          
    SexCode INT,                             
    HairCode VARCHAR(2),                     
    
    Sire_KettoNum VARCHAR(10),
    Dam_KettoNum VARCHAR(10),
    
    RegDate DATE,                            --For temporal splitting
    Source_System VARCHAR(20),               --Source table
    
    BreederCode VARCHAR(8),                  --Farm
    SanchiName NVARCHAR(20)                  --Region
);