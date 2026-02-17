{-# LANGUAGE OverloadedRecordDot #-}
{-# OPTIONS_GHC -Wno-missing-methods #-}

module Main where

import qualified Data.ByteString.Lazy as L
import qualified Data.ByteString.Lazy.Char8 as LC8
import qualified Data.Set as Set
import Network.HTTP.Conduit (simpleHttp)
import Relude (Bifunctor (second), ordNub, sort, whenM)
import System.Directory (doesFileExist)
import System.Random.Shuffle (shuffleM)

data Value = Value
  { _data :: Float, -- scalar value of this node calculated during forward pass
    _grad :: Float, -- derivative of the loss w.r.t. this node, calculated in backward pass
    _children :: [Value], -- children of this node in the computation graph
    _local_grads :: [Float] -- local derivative of this node w.r.t. its children
  }
  deriving (Eq, Show, Ord)

-- Not sure what to do with gradients...
instance Num Value where
  fromInteger n = Value (fromInteger n) 0 [] []
  a + b = Value (a._data + b._data) 0 [a, b] [1, 1]
  a - b = Value (a._data - b._data) 0 [a, b] [1, -1]
  a * b = Value (a._data * b._data) 0 [a, b] [b._data, a._data]
  negate a = a * (-1)

instance Floating Value where
  log a = Value (log a._data) 0 [a] [1 / a._data]
  a ** b = Value (a._data ** b._data) 0 [a] [b._data * a._data ** (b._data - 1)] -- Caution: b is not being accounted for as a value
  exp a = Value (exp a._data) 0 [a] [exp a._data]

relu :: Value -> Value
relu a = Value (max 0 a._data) 0 [a] [fromIntegral $ fromEnum $ a._data > 0]

instance Fractional Value where
  fromRational x = Value (fromRational x) 0 [] []
  a / b = a * b ** (-1)

revTopo :: Set.Set Value -> Value -> (Set.Set Value, [Value])
revTopo visited x | x `Set.member` visited = (visited, [])
revTopo visited x = (v', x : childrenList)
  where
    (v', childrenList) = foldl step (Set.insert x visited, []) x._children
    step (v, acc) child = second (acc ++) $ revTopo v child

main :: IO ()
main = do
  let url = "https://raw.githubusercontent.com/karpathy/makemore/988aa59/names.txt"
  whenM (doesFileExist "input.txt") $ simpleHttp url >>= L.writeFile "input.txt"
  docs <- L.readFile "input.txt" >>= shuffleM . LC8.words
  let uchars = ordNub $ sort $ LC8.unpack $ L.concat docs
      bos = length uchars
      vocab = length uchars + 1
  putStrLn "Hello, Haskell!"
