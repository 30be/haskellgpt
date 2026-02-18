{-# LANGUAGE DeriveFunctor #-}
{-# LANGUAGE OverloadedRecordDot #-}
{-# OPTIONS_GHC -Wno-name-shadowing #-}
{-# OPTIONS_GHC -Wno-type-defaults #-}

module Main where

import qualified Data.ByteString.Lazy as L
import qualified Data.ByteString.Lazy.Char8 as LC8
import Data.List (foldl1')
import qualified Data.Set as Set
import qualified Data.Vector as V
import Network.HTTP.Conduit (simpleHttp)
import Relude (Bifunctor (second), Map, foldl', mapAccumL, ordNub, replicateM, sort, whenM, (&), (<&>))
import System.Directory (doesFileExist)
import System.Random (Random (randomR), StdGen, mkStdGen, newStdGen, randomRIO)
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
  sqrt a = Value (sqrt a._data) 0 [a] [1 / 2 / sqrt a._data]

relu :: Value -> Value
relu a = Value (max 0 a._data) 0 [a] [fromIntegral $ fromEnum $ a._data > 0]

instance Fractional Value where
  fromRational x = Value (fromRational x) 0 [] []
  a / b = a * b ** (-1)

revTopo :: Set.Set Value -> Value -> (Set.Set Value, [Value])
revTopo visited x | x `Set.member` visited = (visited, [])
revTopo visited x = (v', x : childrenList)
  where
    (v', childrenList) = foldl' step (Set.insert x visited, []) x._children
    step (v, acc) child = second (acc ++) $ revTopo v child

n_embd = 16

n_head = 4

n_layer = 1

block_size = 16

head_dim = n_embd / n_head

vocab_size = 27

-- matrix nout nin  [[Value(random.gauss(0, 0.08)) for _ in range(nin)] for _ in range(nout)]

data Matrix' a = Matrix {w :: Int, h :: Int, getVector :: V.Vector a} deriving (Eq, Show, Functor)

type Matrix = Matrix' Value

type VV = V.Vector Value

gaussSequence :: Float -> IO [Value]
gaussSequence stdDev = do
  u1 <- randomRIO (0, 1)
  u2 <- randomRIO (0, 2 * pi)
  let mag = stdDev * sqrt (-(2 * log u1))
      z0 = fromRational $ toRational $ mag * cos u2
      z1 = fromRational $ toRational $ mag * sin u2
  ([z0, z1] <>) <$> gaussSequence stdDev

randomMatrix :: Int -> Int -> IO Matrix
randomMatrix w h = Matrix w h . V.fromListN (w * h) <$> gaussSequence 0.08

data NN = NN
  { wte :: Matrix,
    wpe :: Matrix,
    lm_head :: Matrix,
    layers :: [Layer]
  }

data Layer = Layer
  { attn_wq :: Matrix,
    attn_wk :: Matrix,
    attn_wv :: Matrix,
    attn_wo :: Matrix,
    mlp_fc1 :: Matrix,
    mlp_fc2 :: Matrix
  }

mkLayers :: IO NN
mkLayers =
  NN
    <$> randomMatrix vocab_size n_embd
    <*> randomMatrix block_size n_embd
    <*> randomMatrix vocab_size n_embd
    <*> replicateM
      n_layer
      ( Layer
          <$> randomMatrix n_embd n_embd
          <*> randomMatrix n_embd n_embd
          <*> randomMatrix n_embd n_embd
          <*> randomMatrix n_embd n_embd
          <*> randomMatrix (4 * n_embd) n_embd
          <*> randomMatrix n_embd (4 * n_embd)
      )

(*^) :: Matrix -> VV -> VV
(Matrix w h m) *^ v = V.generate h $ \row -> V.sum $ v *. (V.slice (row * w) w m)

(+.) = V.zipWith (+)

(*.) = V.zipWith (*)

row :: Matrix' a -> Int -> V.Vector a
row (Matrix w _h m) r = V.slice (r * w) w m

softmax :: [Value] -> [Value]
softmax logits = normalize $ exp . subtract (maximum logits) <$> logits -- -max is for stability

normalize :: (Functor f, Fractional b, Foldable f) => f b -> f b
normalize xs = (/ sum xs) <$> xs

-- | |data| / sqrt n projects onto a hypersphere of a given radius, bringing it to a stable thing
-- todo: Try to get rid of the (/length x ... thing) here
rmsnorm :: (Functor t, Floating a, Foldable t) => t a -> t a
rmsnorm x = x <&> (/ sqrt (sum ((^ 2) <$> x) / fromIntegral (length x) + 1e-5))

gpt :: Int -> Int -> [[VV]] -> [[VV]] -> NN -> (VV, [(VV, VV)])
gpt tokenId posId keys values net = (net.lm_head *^ out, kv)
  where
    (out, kv) = mapAccumL applyLayer input $ zip [0 ..] net.layers
    tokenEmbedding = net.wte `row` tokenId
    posEmbedding = net.wte `row` posId
    input = rmsnorm $ tokenEmbedding +. posEmbedding
    applyLayer :: VV -> (Int, Layer) -> (VV, (VV, VV))
    applyLayer x (li, layer) = (x +. attention +. mlp, (k, v))
      where
        q = layer.attn_wq *^ x
        k = layer.attn_wk *^ x
        v = layer.attn_wv *^ x
        attention = layer.attn.wo *^ V.concat (headN <$> [1 .. n_head])
        mlp = (layer.mlp_fc2 *^) $ fmap relu $ (layer.mlp_fc1 *^) $ rmsnorm attention
        headN n = foldl1' (+.) (zipWith (\w v -> (w *) <$> v) weights vh)
          where
            hs = head_dim * n
            qh = V.slice hs head_dim q
            vh = V.slice hs head_dim <$> values !! li
            kh = V.slice hs head_dim <$> keys !! li
            weights = softmax $ sum . (*. qh) <$> kh

main :: IO ()
main = do
  let url = "https://raw.githubusercontent.com/karpathy/makemore/988aa59/names.txt"
  whenM (doesFileExist "input.txt") $ simpleHttp url >>= L.writeFile "input.txt"
  docs <- L.readFile "input.txt" >>= shuffleM . LC8.words
  let uchars = ordNub $ sort $ LC8.unpack $ L.concat docs
      bos = length uchars
      vocab = length uchars + 1
  putStrLn "Hello, Haskell!"
